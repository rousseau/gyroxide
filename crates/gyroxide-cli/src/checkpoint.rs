//! Restart points of `gyroxide run`: a folder with `x.npy`, `v.npy`, `growth_prev.npy` and `state.json`.
//!
//! The previous restart point is only removed once the new one is complete, on disk and in place: a full disk, a crash
//! or a diverged state never costs the last good one.

use anyhow::{bail, Context, Result};
use gyroxide_validate::npy;
use std::path::{Path, PathBuf};

pub struct Checkpoint {
    pub step: usize,
    pub t: f64,
    pub x: Vec<[f64; 3]>,
    pub v: Vec<[f64; 3]>,
    /// Growth per tetrahedron at the previous step.
    pub growth: Vec<f64>,
}

/// `dir` with a suffix added to its name (`checkpoint` -> `checkpoint.old`).
fn sibling(dir: &Path, suffix: &str) -> PathBuf {
    let mut s = dir.as_os_str().to_owned();
    s.push(suffix);
    s.into()
}

impl Checkpoint {
    /// Replaces the restart point `dir`. A non-finite state is refused and the previous one kept.
    pub fn save(&self, dir: &Path) -> Result<()> {
        let rows_ok = |r: &[[f64; 3]]| r.iter().flatten().all(|v| v.is_finite());
        if !(self.t.is_finite() && rows_ok(&self.x) && rows_ok(&self.v) && self.growth.iter().all(|v| v.is_finite())) {
            bail!(
                "non-finite state at step {}: checkpoint not written, {} left as it was",
                self.step,
                dir.display()
            );
        }
        let (tmp, old) = (sibling(dir, ".tmp"), sibling(dir, ".old"));
        if tmp.exists() {
            std::fs::remove_dir_all(&tmp)?;
        }
        self.write_files(&tmp)
            .with_context(|| format!("writing the checkpoint {}", tmp.display()))?;
        if dir.exists() {
            // `old` is only a leftover here: `dir` is newer.
            if old.exists() {
                std::fs::remove_dir_all(&old)?;
            }
            std::fs::rename(dir, &old)?;
        }
        std::fs::rename(&tmp, dir)?;
        if old.exists() {
            std::fs::remove_dir_all(&old)?;
        }
        Ok(())
    }

    fn write_files(&self, tmp: &Path) -> Result<()> {
        std::fs::create_dir_all(tmp)?;
        npy::write_rows3(tmp.join("x.npy"), &self.x)?;
        npy::write_rows3(tmp.join("v.npy"), &self.v)?;
        npy::write_f64(tmp.join("growth_prev.npy"), &[self.growth.len()], &self.growth)?;
        std::fs::write(
            tmp.join("state.json"),
            serde_json::json!({ "step": self.step, "t": self.t }).to_string(),
        )?;
        for f in ["x.npy", "v.npy", "growth_prev.npy", "state.json"] {
            std::fs::OpenOptions::new().write(true).open(tmp.join(f))?.sync_all()?;
        }
        Ok(())
    }

    /// Reads the restart point `dir`, or the previous one (`<dir>.old`) when a run stopped between the two renames of
    /// [`Checkpoint::save`].
    pub fn load(dir: &Path, n_nodes: usize, n_tets: usize) -> Result<Self> {
        let old = sibling(dir, ".old");
        let dir = if !dir.exists() && old.exists() {
            println!("  {} is missing, reading {}", dir.display(), old.display());
            old.as_path()
        } else {
            dir
        };
        let state_path = dir.join("state.json");
        let state: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&state_path).with_context(|| format!("reading {}", state_path.display()))?,
        )?;
        let array = |name: &str| npy::read(dir.join(name)).with_context(|| format!("reading {name}"));
        let c = Self {
            step: state["step"].as_u64().context("checkpoint step")? as usize,
            t: state["t"].as_f64().context("checkpoint t")?,
            x: array("x.npy")?.rows3().context("x.npy")?,
            v: array("v.npy")?.rows3().context("v.npy")?,
            growth: array("growth_prev.npy")?.data,
        };
        if c.x.len() != n_nodes || c.v.len() != n_nodes || c.growth.len() != n_tets {
            bail!("checkpoint does not match the mesh");
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(step: usize) -> Checkpoint {
        Checkpoint {
            step,
            t: 0.5,
            x: vec![[step as f64; 3]; 4],
            v: vec![[0.0; 3]; 4],
            growth: vec![0.1; 2],
        }
    }

    fn folder(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gyroxide-ckpt-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn replaces_the_previous_one_and_leaves_nothing_else() {
        let d = folder("replace");
        let dir = d.join("ck0.5");
        state(1).save(&dir).unwrap();
        state(2).save(&dir).unwrap();
        let c = Checkpoint::load(&dir, 4, 2).unwrap();
        assert_eq!((c.step, c.t, c.x[3]), (2, 0.5, [2.0; 3]));
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn keeps_the_last_good_one() {
        let d = folder("keep");
        let dir = d.join("checkpoint");
        state(1).save(&dir).unwrap();
        // Diverged state.
        let mut bad = state(2);
        bad.v[1][2] = f64::NAN;
        assert!(bad.save(&dir).is_err());
        assert_eq!(Checkpoint::load(&dir, 4, 2).unwrap().step, 1);
        // Write that fails (the temporary folder cannot be created).
        std::fs::write(d.join("file"), "").unwrap();
        assert!(state(2).write_files(&d.join("file/x")).is_err());
        // Run stopped between the two renames.
        std::fs::rename(&dir, d.join("checkpoint.old")).unwrap();
        assert_eq!(Checkpoint::load(&dir, 4, 2).unwrap().step, 1);
        state(3).save(&dir).unwrap();
        assert_eq!(Checkpoint::load(&dir, 4, 2).unwrap().step, 3);
        assert!(!d.join("checkpoint.old").exists());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn refuses_velocities_of_another_mesh() {
        let d = folder("size");
        let dir = d.join("checkpoint");
        let mut c = state(1);
        c.v.pop();
        c.save(&dir).unwrap();
        assert!(Checkpoint::load(&dir, 4, 2).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }
}
