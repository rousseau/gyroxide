//! `gyroxide` command-line driver.

mod describe;
mod surface;
mod white;

use anyhow::{bail, Context, Result};
use burn::tensor::{Device, DeviceKind, FloatDType};
use clap::{Parser, Subcommand, ValueEnum};
use gyroxide_io::contrat::{self, avec_hemi};
use gyroxide_io::{SequenceRow, SequenceWriter, State, Status};
use gyroxide_mesh::{generate, netgen, normalize, vtk, vtu, TetMesh};
use gyroxide_model::{GrowthMask, MeshNormalization, Params, Preset};
use gyroxide_sim::{Simulation, Snapshot, TraceSink};
use gyroxide_validate::{compare_dirs, list_steps, NpyTraceWriter, TraceLayout, TraceMeta};
use std::path::{Path, PathBuf};
use std::time::Instant;
use surface::SurfaceOut;
use white::WhiteOut;

#[derive(Parser)]
#[command(
    name = "gyroxide",
    version,
    about = "Cortical folding by tangential growth (Tallinen et al. 2016) on Burn",
    arg_required_else_help = true
)]
struct Cli {
    /// Prints on standard output the JSON description of the commands guioxide can launch (schema
    /// `oxide-describe/1`) and exits; reads and writes nothing else
    #[arg(long)]
    describe: bool,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Copy, Clone, ValueEnum)]
enum BackendKind {
    /// The fastest the machine offers: CUDA when built with the `cuda` feature and an NVIDIA driver is loaded, else wgpu.
    Auto,
    /// GPU through wgpu (Metal / Vulkan / DX12), f32, with kernel fusion.
    Wgpu,
    /// NVIDIA GPU through CUDA (build with `--features cuda`), f32, with kernel fusion.
    Cuda,
    /// CPU reference, f64.
    Ndarray,
}

impl BackendKind {
    /// `Auto` resolved to the backend actually used.
    fn resolve(self) -> BackendKind {
        match self {
            BackendKind::Auto if cfg!(feature = "cuda") && nvidia_driver() => BackendKind::Cuda,
            BackendKind::Auto if cfg!(feature = "wgpu") => BackendKind::Wgpu,
            BackendKind::Auto => BackendKind::Ndarray,
            other => other,
        }
    }
}

/// True when an NVIDIA driver is loaded (Linux): reads one file, loads no CUDA library.
fn nvidia_driver() -> bool {
    cfg!(target_os = "linux") && std::path::Path::new("/proc/driver/nvidia/version").is_file()
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum Hemi {
    #[value(name = "L", alias = "l")]
    L,
    #[value(name = "R", alias = "r")]
    R,
}

impl Hemi {
    fn letter(self) -> char {
        match self {
            Hemi::L => 'L',
            Hemi::R => 'R',
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Runs a simulation.
    Run(Box<RunArgs>),
    /// Prints the TOML parameters of a preset (tallinen2016, braingrowth).
    Preset { name: String },
    /// Tetrahedral mesh of a session (gyroxide#5), initial state of `run --bids`: from the white and
    /// pial surfaces and the cortex mask written by `surfx run --bids`, with TetGen run as an external
    /// program (never linked). Writes derivatives/gyroxide/sub-X[/ses-Y]/anat/
    /// sub-X[_ses-Y]_hemi-H_desc-<desc>_tet.vtu, in mm in the frame of the image, with the per-node
    /// fields gray_matter (1 grey matter, 0 white matter: inside the white surface) and cortex (cortex
    /// mask of the nearest pial vertex).
    Mesh(MeshArgs),
    /// Cleans an existing tetrahedral .vtu before `run`: removes the flat tetrahedra spanned by four surface
    /// vertices (as `mesh` does), keeping the nodes and the per-node fields.
    Clean {
        input: PathBuf,
        output: PathBuf,
        /// Height threshold, as a fraction of the median surface edge.
        #[arg(long, default_value_t = gyroxide_mesh::clean::DEFAULT_SLIVER_HEIGHT)]
        sliver_height: f64,
    },
    /// Isotropic remeshing of a closed surface (GIfTI), for the folding measures (tools/plissement.py): the mean
    /// and Gaussian curvatures are then measured at the same edge length whatever the density of the input
    /// surface. Botsch-Kobbelt remesher of surfoxide (split, collapse, flip, tangential relaxation, projection
    /// on the input). Coordinates and GIfTI metadata are kept.
    Remesh {
        input: PathBuf,
        output: PathBuf,
        /// Target edge length, in the units of the surface (mm).
        #[arg(long)]
        target: f64,
        /// Remeshing iterations.
        #[arg(long, default_value_t = 5)]
        iterations: usize,
    },
    /// Writes a voxel-ball test mesh in Netgen .mesh format.
    Ball {
        /// Cubes per diameter.
        #[arg(long, default_value_t = 8)]
        n: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Scorecard of a run (atlas or subject): rigid deviation in mm at S^200, S^50 and vertex scale, mean
    /// curvature correlation, fold depth, area, gyrification index and thickness against the dHCP atlas of the
    /// same gestational week, curvature power by band, inverted elements and final residual. Writes
    /// scorecard.json. Everything after `eval` goes to tools/scorecard.py (`gyroxide eval --help` lists the
    /// options): `eval <run> --week SG`, `eval --persistence` (atlas w-1 against atlas w), `eval --compare A B`.
    #[command(disable_help_flag = true)]
    Eval {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Benchmark over datasets (dHCP, CRL, macaque, ferret, Babofet…): one TOML manifest per dataset
    /// (benchmarks/<set>.toml) and one chain, Garage fetch -> BIDS -> surfx -> mesh -> simulation -> measures ->
    /// report, with provenance (docs/benchmark.md). Everything after `bench` goes to tools/bench.py
    /// (`gyroxide bench --help` lists the stages): `bench benchmarks/dhcp.toml --etapes fetch,measure,report`.
    #[command(disable_help_flag = true)]
    Bench {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Compares two trace directories step by step.
    Compare {
        ours: PathBuf,
        reference: PathBuf,
        /// File pattern of reference positions, e.g. "pos_{step:07}.npy".
        #[arg(long)]
        ref_positions: Option<String>,
        /// File pattern of reference forces.
        #[arg(long)]
        ref_forces: Option<String>,
    },
}

#[derive(clap::Args)]
struct MeshArgs {
    /// Root of the BIDS dataset (or its sourcedata/).
    #[arg(long)]
    bids: PathBuf,
    #[arg(long)]
    participant: String,
    #[arg(long)]
    session: Option<String>,
    /// Study root holding derivatives/ (default: as for `run --bids`).
    #[arg(long)]
    output_dir: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = Hemi::L)]
    hemi: Hemi,
    /// TetGen executable (external program, AGPL: never linked to gyroxide). Default: found
    /// automatically (GYROXIDE_TETGEN, PATH, ~/.local/bin, conda/mamba environment `tetgen`).
    #[arg(long)]
    tetgen: Option<PathBuf>,
    /// TetGen switches (Y keeps the pial triangles exactly).
    #[arg(long, default_value = gyroxide_mesh::tetgen::DEFAULT_SWITCHES)]
    switches: String,
    /// desc- entity of the output (the method).
    #[arg(long, default_value = DEFAULT_MESH_DESC)]
    desc: String,
    /// Removes the flat tetrahedra spanned by four surface vertices (height below this fraction of the
    /// median surface edge; 0: none removed): with Y, TetGen leaves some in narrow sulci, and the explicit
    /// integration diverges on them (E78).
    #[arg(long, default_value_t = gyroxide_mesh::clean::DEFAULT_SLIVER_HEIGHT)]
    sliver_height: f64,
}

/// desc- entity of the session meshes written by `gyroxide mesh` (and read by default by `run --bids`).
const DEFAULT_MESH_DESC: &str = "tetgen";

#[derive(clap::Args)]
struct RunArgs {
    /// Parameter preset.
    #[arg(long, default_value = "tallinen2016")]
    preset: String,
    /// TOML parameter file (overrides the preset).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Initial state: Netgen .mesh, or .vtu of `gyroxide mesh` (in mm, normalised for the computation).
    /// Without it, a voxel ball is generated (uniform growth, no midplane); in BIDS mode the default is
    /// the session mesh derivatives/gyroxide/…/sub-X[_ses-Y]_hemi-H_desc-<mesh-desc>_tet.vtu.
    #[arg(long)]
    mesh: Option<PathBuf>,
    /// desc- entity of the default session mesh in BIDS mode.
    #[arg(long, default_value = DEFAULT_MESH_DESC)]
    mesh_desc: String,
    /// Reference trace directory: read the mesh from its `static/` NPY files
    /// (X0, tets, faces; same node order, no normalisation applied).
    #[arg(long, conflicts_with = "mesh")]
    ref_static: Option<PathBuf>,
    /// Cubes per diameter of the generated voxel ball.
    #[arg(long, default_value_t = 8)]
    ball: usize,
    #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
    backend: BackendKind,
    /// Stop after this many steps (default: until t_end).
    #[arg(long)]
    steps: Option<usize>,
    /// Output directory.
    #[arg(long, default_value = "out")]
    out: PathBuf,
    /// Print diagnostics every N steps (the C code uses 500).
    #[arg(long, default_value_t = 500)]
    print_every: usize,
    /// Write NPY traces every N steps (0 = never).
    #[arg(long, default_value_t = 0)]
    trace_every: usize,
    /// Save a restart point every N steps in <out>/checkpoint (0 = never).
    #[arg(long, default_value_t = 0)]
    checkpoint_every: usize,
    /// Resume from a checkpoint directory written by --checkpoint-every.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// First step written to the NPY traces.
    #[arg(long, default_value_t = 0)]
    trace_from: usize,
    /// Write the surface (GIfTI, image space in mm: inverse of the mesh normalisation) every N
    /// steps (0 = only the final surface).
    #[arg(long, default_value_t = 0)]
    surface_every: usize,
    /// Hemisphere of the surface (GIfTI AnatomicalStructurePrimary, BIDS hemi- entity).
    #[arg(long, value_enum, default_value_t = Hemi::L)]
    hemi: Hemi,
    /// Debugging: also write a VTK legacy surface every N steps, in the normalised frame of the
    /// computation (0 = never).
    #[arg(long, default_value_t = 0)]
    vtk_every: usize,
    /// Use the restoring sign for the midplane force (the reference codes push
    /// crossing nodes further away; see docs/model.md).
    #[arg(long)]
    midplane_restoring: bool,
    /// Overrides the mesh spacing a (sets dt and the contact skins). For a .vtu session mesh the
    /// default is the shortest surface edge: the TetGen meshes hold flat tetrahedra against the pial
    /// surface and a = mean edge gives NaN within a few hundred steps (about 4x slower, until the
    /// isosurface stuffing of gyroxide#5).
    #[arg(long)]
    mesh_spacing: Option<f64>,
    /// Growth mask gr = 1 everywhere. Needed for a session hemisphere: the default ellipsoid mask of
    /// the presets is made for Tallinen's brain mesh.
    #[arg(long)]
    uniform_growth: bool,
    /// Growth mask gr read from a node field of the initial .vtu, e.g. `cortex` (written by
    /// `gyroxide mesh` from the cortex mask of surfx: 0 on the medial wall, no growth there).
    #[arg(long, value_name = "FIELD", conflicts_with = "uniform_growth")]
    growth_field: Option<String>,
    #[arg(long)]
    no_contact: bool,
    /// No midplane. Needed for a session hemisphere: the midplane of the presets (y' = -0.004 in
    /// tallinen2016) cuts a normalised hemisphere in its middle.
    #[arg(long)]
    no_midplane: bool,
    /// BIDS mode: root of the BIDS dataset (or its sourcedata/). The run is written to
    /// <study>/derivatives/gyroxide/sub-X[/ses-Y]/anat/run-<label>/ (config.toml, status.json,
    /// sequence.tsv, one GIfTI surface per output), instead of --out. For a session hemisphere
    /// (default initial state: the .vtu of `gyroxide mesh`), also give --growth-field cortex (or
    /// --uniform-growth) and --no-midplane; the mesh spacing defaults to the shortest surface edge
    /// (see --mesh-spacing).
    #[arg(long, requires_all = ["participant", "label"])]
    bids: Option<PathBuf>,
    /// BIDS participant (without sub-).
    #[arg(long, requires = "bids")]
    participant: Option<String>,
    /// BIDS session (without ses-).
    #[arg(long, requires = "bids")]
    session: Option<String>,
    /// Study root receiving derivatives/ (default: the parent of the BIDS root if it is named
    /// sourcedata/, otherwise the root itself).
    #[arg(long, requires = "bids")]
    output_dir: Option<PathBuf>,
    /// Run label (letters and digits): run-<label>/.
    #[arg(long, requires = "bids")]
    label: Option<String>,
}

/// Surfaces written every 1000 steps in BIDS mode when --surface-every is not given.
const BIDS_SURFACE_EVERY: usize = 1000;

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.describe {
        println!("{}", serde_json::to_string_pretty(&describe::document())?);
        return Ok(());
    }
    let Some(cmd) = cli.cmd else {
        // `arg_required_else_help` already handles a bare call; only `--describe` alone remains, handled above.
        <Cli as clap::CommandFactory>::command().print_help()?;
        std::process::exit(2);
    };
    match cmd {
        Cmd::Run(args) => run(*args),
        Cmd::Preset { name } => {
            let p = Preset::from_key(&name).with_context(|| format!("unknown preset '{name}'"))?;
            print!("{}", p.params().to_toml()?);
            Ok(())
        }
        Cmd::Mesh(args) => mesh_session(&args),
        Cmd::Clean {
            input,
            output,
            sliver_height,
        } => {
            let (mut m, fields) = vtu::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let r = gyroxide_mesh::clean::remove_boundary_slivers(&mut m, sliver_height);
            vtu::write(&output, &m, &fields).with_context(|| format!("writing {}", output.display()))?;
            println!(
                "{}: {} flat surface tetrahedra removed, {} kept (removing them would open the surface), {} nodes, {} tets",
                output.display(),
                r.removed,
                r.kept,
                m.n_nodes(),
                m.n_tets()
            );
            Ok(())
        }
        Cmd::Remesh {
            input,
            output,
            target,
            iterations,
        } => {
            if target.is_nan() || target <= 0.0 {
                bail!("--target must be positive ({target})");
            }
            let (mesh, meta) =
                surfoxide_io::gifti::read_surface(&input).with_context(|| format!("reading {}", input.display()))?;
            let params = surfoxide_remesh::RemeshParams {
                iterations,
                ..surfoxide_remesh::RemeshParams::new(target)
            };
            let out = surfoxide_remesh::remesh(&mesh, &params)
                .map_err(|e| anyhow::anyhow!("{}: not a closed manifold surface ({e:?})", input.display()))?;
            surfoxide_io::gifti::write_surface(&output, &out, &meta)
                .with_context(|| format!("writing {}", output.display()))?;
            println!(
                "{}: {} -> {} vertices, target edge {target}",
                output.display(),
                mesh.vertices().len(),
                out.vertices().len()
            );
            Ok(())
        }
        Cmd::Eval { args } => eval(&args),
        Cmd::Bench { args } => run_tool("bench.py", &args),
        Cmd::Ball { n, out } => {
            let m = generate::voxel_ball(n, 1.0);
            netgen::write(&m, &out)?;
            println!(
                "{}: {} nodes, {} tets, {} faces",
                out.display(),
                m.n_nodes(),
                m.n_tets(),
                m.n_faces()
            );
            Ok(())
        }
        Cmd::Compare {
            ours,
            reference,
            ref_positions,
            ref_forces,
        } => {
            let ours_layout = TraceLayout::default();
            let ref_layout = match ref_positions {
                Some(p) => TraceLayout {
                    positions: p,
                    forces: ref_forces,
                },
                None => TraceLayout::default(),
            };
            let steps = list_steps(&ours)?;
            let rep = compare_dirs(&ours, &ours_layout, &reference, &ref_layout, &steps)?;
            if rep.is_empty() {
                bail!("no common step between the two traces");
            }
            for r in &rep {
                println!("{}", serde_json::to_string(r)?);
            }
            Ok(())
        }
    }
}

/// The metrics (cotangent Laplacian, heat-kernel bands, convex hull) live in tools/*.py, the same code as the
/// tables of the paper: `eval` is the single entry point and runs tools/scorecard.py, so that no definition
/// exists twice. `GYROXIDE_TOOLS` overrides the tools directory (default: the checkout this binary was built
/// from), `GYROXIDE_PYTHON` the interpreter (default `python3`; needs numpy, scipy, nibabel). `bench` runs
/// tools/bench.py the same way.
fn tool_script(name: &str) -> Result<PathBuf> {
    let dir = std::env::var_os("GYROXIDE_TOOLS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools")));
    let script = dir.join(name);
    if !script.is_file() {
        bail!(
            "{} not found: set GYROXIDE_TOOLS to the tools/ directory of the gyroxide checkout",
            script.display()
        );
    }
    Ok(script)
}

fn eval(args: &[String]) -> Result<()> {
    run_tool("scorecard.py", args)
}

/// Runs a tools/ script with `GYROXIDE_PYTHON` (default `python3`), passing the arguments through and its exit code back.
fn run_tool(name: &str, args: &[String]) -> Result<()> {
    let script = tool_script(name)?;
    let python = std::env::var_os("GYROXIDE_PYTHON").unwrap_or_else(|| "python3".into());
    let status = std::process::Command::new(&python)
        .arg(&script)
        .args(args)
        .status()
        .with_context(|| format!("cannot run {}", python.to_string_lossy()))?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

fn mesh_session(args: &MeshArgs) -> Result<()> {
    use surfoxide_io::bids;
    let session = args.session.as_deref();
    let h = args.hemi.letter();
    // TetGen first: a missing executable fails before any reading.
    let tetgen = match &args.tetgen {
        Some(p) => p.clone(),
        None => gyroxide_mesh::tetgen::locate()?,
    };
    // surfx outputs: under --output-dir first (a chain run with the same --output-dir), then in the study.
    let mut src = None;
    for out in [args.output_dir.as_deref(), None] {
        let d = bids::derivative_dir(&args.bids, out, bids::PIPELINE_SURFACES, &args.participant, session)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if d.anat
            .join(format!("{}{}", d.prefix, avec_hemi(contrat::ENTREE_PIALE, h)))
            .is_file()
        {
            src = Some(d);
            break;
        }
        src.get_or_insert(d);
    }
    let src = src.expect("at least one candidate");
    let input = |suffix: &str| src.anat.join(format!("{}{}", src.prefix, avec_hemi(suffix, h)));
    let read = |name: &str| {
        let p = input(name);
        surfoxide_io::gifti::read_surface(&p).with_context(|| format!("reading {}", p.display()))
    };
    let (pial, _) = read(contrat::ENTREE_PIALE)?;
    let (white, _) = read(contrat::ENTREE_BLANCHE)?;
    let cortex_path = input(contrat::ENTREE_CORTEX);
    let cortex = surfoxide_io::gifti::read_fields(&cortex_path)
        .with_context(|| format!("reading {}", cortex_path.display()))?
        .into_iter()
        .next()
        .with_context(|| format!("{}: no field", cortex_path.display()))?
        .values;
    let nv = pial.vertices().len();
    if cortex.len() != nv {
        bail!("cortex mask: {} values for {nv} pial vertices", cortex.len());
    }
    let work = std::env::temp_dir().join(format!("gyroxide-mesh-{}", std::process::id()));
    let t0 = Instant::now();
    let mut mesh =
        gyroxide_mesh::tetgen::tetrahedralise(&tetgen, pial.vertices(), pial.faces(), &args.switches, &work)?;
    let _ = std::fs::remove_dir_all(&work);
    let slivers = if args.sliver_height > 0.0 {
        gyroxide_mesh::clean::remove_boundary_slivers(&mut mesh, args.sliver_height)
    } else {
        gyroxide_mesh::clean::Slivers::default()
    };
    let white_matter = gyroxide_mesh::inside::inside(&mesh.nodes, white.vertices(), white.faces());
    let near = gyroxide_mesh::distance::nearest(&mesh.nodes, &mesh.nodes[..nv]);
    let gray: Vec<f64> = white_matter.iter().map(|&w| if w { 0.0 } else { 1.0 }).collect();
    let cortex_nodes: Vec<f64> = near.index.iter().map(|&i| cortex[i as usize]).collect();
    let dst = bids::derivative_dir(
        &args.bids,
        args.output_dir.as_deref(),
        gyroxide_io::PIPELINE,
        &args.participant,
        session,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    std::fs::create_dir_all(&dst.anat)?;
    let out = dst
        .anat
        .join(format!("{}{}", dst.prefix, contrat::suffixe_maillage(h, &args.desc)));
    vtu::write(
        &out,
        &mesh,
        &[
            vtu::PointField {
                name: "gray_matter".into(),
                values: gray.clone(),
            },
            vtu::PointField {
                name: "cortex".into(),
                values: cortex_nodes,
            },
        ],
    )?;
    gyroxide_io::ecrire_dataset_description(
        &dst.pipeline,
        &gyroxide_io::Generator {
            name: "gyroxide mesh".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            commit: option_env!("GYROXIDE_COMMIT").map(str::to_string),
            command_line: Some(std::env::args().collect::<Vec<_>>().join(" ")),
        },
    )?;
    let vmin = (0..mesh.tets.len())
        .map(|i| mesh.tet_volume(i))
        .fold(f64::INFINITY, f64::min);
    let (dlo, dhi) = mesh.dihedral_range_deg();
    let n_wm = white_matter.iter().filter(|&&w| w).count();
    println!(
        "{}: {} nodes ({nv} pial), {} tets ({} flat surface tets removed, {} kept), {} white-matter nodes ({:.1} %) | min volume {vmin:.3e} mm3, dihedral {dlo:.1}-{dhi:.1} deg | {:.1}s",
        out.display(),
        mesh.n_nodes(),
        mesh.tets.len(),
        slivers.removed,
        slivers.kept,
        n_wm,
        100.0 * n_wm as f64 / mesh.n_nodes() as f64,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn load_params(args: &RunArgs) -> Result<Params> {
    let mut p = match &args.config {
        Some(path) => Params::load(path).with_context(|| format!("reading {}", path.display()))?,
        None => Preset::from_key(&args.preset)
            .with_context(|| format!("unknown preset '{}' (tallinen2016, braingrowth)", args.preset))?
            .params(),
    };
    if let Some(a) = args.mesh_spacing {
        p.dynamics.mesh_spacing = a;
    }
    if args.uniform_growth {
        p.growth_mask = GrowthMask::Uniform;
    }
    if let Some(name) = &args.growth_field {
        p.growth_mask = GrowthMask::MeshField {
            name: name.clone(),
            values: Vec::new(),
        };
    }
    if args.no_contact {
        p.contact.enabled = false;
    }
    if args.no_midplane {
        p.contact.midplane = None;
    }
    if args.midplane_restoring {
        p.contact.midplane_restoring = true;
    }
    p.validate()?;
    Ok(p)
}

fn load_mesh(args: &RunArgs, params: &mut Params) -> Result<(TetMesh, String, normalize::Transform)> {
    if let Some(dir) = &args.ref_static {
        let m = gyroxide_validate::load_static_mesh(dir)?;
        m.validate()?;
        params.normalization = MeshNormalization::None;
        return Ok((
            m,
            format!("{} (static)", dir.display()),
            normalize::Transform::identity(),
        ));
    }
    match &args.mesh {
        Some(path) => {
            let is_vtu = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("vtu"));
            let mut m = if is_vtu {
                let (m, fields) = vtu::read(path).with_context(|| format!("reading {}", path.display()))?;
                params
                    .growth_mask
                    .fill_field(fields.iter().map(|f| (f.name.as_str(), f.values.as_slice())))
                    .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
                if params.normalization == MeshNormalization::None {
                    // A .vtu session mesh is in mm: it is always normalised for the computation.
                    params.normalization = MeshNormalization::BrainGrowthWhole;
                    println!("  {}: mesh in mm, normalization = brain_growth_whole", path.display());
                }
                m
            } else {
                params
                    .growth_mask
                    .fill_field([])
                    .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
                netgen::read(path).with_context(|| format!("reading {}", path.display()))?
            };
            let mode = match params.normalization {
                MeshNormalization::None => normalize::Normalization::None,
                MeshNormalization::BrainGrowthWhole => normalize::Normalization::BrainGrowthWhole,
                MeshNormalization::BrainGrowthHalf => normalize::Normalization::BrainGrowthHalf,
            };
            // Kept so that the surfaces are written back in image space (identity for "none").
            let transform = normalize::apply(&mut m, mode);
            if is_vtu && args.mesh_spacing.is_none() {
                // Session meshes vary and hold short surface edges: the spacing a (explicit time step,
                // contact skins) is the shortest surface edge, for stability.
                params.dynamics.mesh_spacing = m.surface_edge_stats().0;
                println!(
                    "  mesh spacing a = {:.5} (shortest surface edge, normalised)",
                    params.dynamics.mesh_spacing
                );
            }
            Ok((m, path.display().to_string(), transform))
        }
        None => {
            let m = generate::voxel_ball(args.ball, 1.0);
            // The brain-specific ellipsoid mask and midplane make no sense on a ball.
            params.growth_mask = GrowthMask::Uniform;
            params.contact.midplane = None;
            if args.mesh_spacing.is_none() {
                // Use the real spacing so that dt and the skins match the mesh.
                params.dynamics.mesh_spacing = m.surface_edge_stats().1;
            }
            Ok((
                m,
                format!("voxel_ball(n={})", args.ball),
                normalize::Transform::identity(),
            ))
        }
    }
}

fn run(mut args: RunArgs) -> Result<()> {
    if let (Some(root), None) = (&args.bids, &args.mesh) {
        // BIDS mode: the session mesh written by `gyroxide mesh` is the default initial state.
        let participant = args.participant.as_deref().context("--bids needs --participant")?;
        let d = surfoxide_io::bids::derivative_dir(
            root,
            args.output_dir.as_deref(),
            gyroxide_io::PIPELINE,
            participant,
            args.session.as_deref(),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let path = d.anat.join(format!(
            "{}{}",
            d.prefix,
            contrat::suffixe_maillage(args.hemi.letter(), &args.mesh_desc)
        ));
        if !path.is_file() {
            bail!(
                "session mesh {} not found: run `gyroxide mesh --bids …` first, or give --mesh",
                path.display()
            );
        }
        args.mesh = Some(path);
    }
    let mut params = load_params(&args)?;
    let (mesh, mesh_name, transform) = load_mesh(&args, &mut params)?;
    params.validate()?;
    let bids = match &args.bids {
        Some(_) => {
            let b = BidsRun::create(&args, &params)?;
            args.out = b.dir.clone();
            if args.surface_every == 0 {
                args.surface_every = BIDS_SURFACE_EVERY;
            }
            Some(b)
        }
        None => None,
    };
    let status = bids.as_ref().map(|b| (b.status_path.clone(), b.status.clone()));
    if let Some((path, _)) = &status {
        watch_interruptions(path.clone());
    }
    let result = dispatch(args, params, mesh, mesh_name, transform, bids);
    if let (Err(e), Some((path, mut st))) = (&result, status) {
        // status.json: failed, with the message (the last step reached is kept when known).
        if let Ok(last) = gyroxide_io::lire_status(&path) {
            st.step = last.step;
            st.total_steps = last.total_steps;
        }
        st.state = State::Failed;
        st.updated = Some(gyroxide_io::now_iso8601());
        st.message = Some(format!("{e:#}"));
        gyroxide_io::ecrire_status(&path, &st)?;
    }
    result
}

/// Steps to run before the next stop of the main loop: up to `stop` (last step of `--steps`) and to the next
/// multiple of `checkpoint_every` (0: no checkpoint). `None`: no limit, the run goes to `t_end`.
fn next_chunk(step: usize, stop: Option<usize>, checkpoint_every: usize) -> Option<usize> {
    let to_stop = stop.map(|s| s.saturating_sub(step));
    if checkpoint_every == 0 {
        return to_stop;
    }
    let to_checkpoint = checkpoint_every - step % checkpoint_every;
    Some(to_stop.map_or(to_checkpoint, |n| n.min(to_checkpoint)))
}

/// status.json of an interrupted run: `failed` with `message`, the last step reached is kept. Does nothing
/// unless the file says `running` (a finished run stays `done`).
fn mark_interrupted(path: &Path, message: &str) {
    let Ok(mut st) = gyroxide_io::lire_status(path) else {
        return;
    };
    if st.state != State::Running {
        return;
    }
    st.state = State::Failed;
    st.updated = Some(gyroxide_io::now_iso8601());
    st.message = Some(message.to_owned());
    let _ = gyroxide_io::ecrire_status(path, &st);
}

/// A panic or a termination signal (TERM, INT, HUP: `suivi --arrete`, Ctrl-C, closed terminal) must not leave
/// status.json at `running`: readers (guioxide, tools/bench.py) would wait for a run that no longer exists.
/// The panic then follows its course, and the signal is raised again with its default action, so the exit
/// status of the process is the same as before.
fn watch_interruptions(status: PathBuf) {
    let path = status.clone();
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        mark_interrupted(&path, &format!("{info}"));
        previous(info);
    }));
    #[cfg(unix)]
    signals::watch(status);
}

#[cfg(unix)]
mod signals {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicI32, Ordering};

    static RECEIVED: AtomicI32 = AtomicI32::new(0);

    extern "C" fn note(signal: libc::c_int) {
        RECEIVED.store(signal, Ordering::SeqCst); // the only thing done in the handler
    }

    /// Installs the handlers and a thread that, once a signal is noted, writes the status then lets the signal
    /// kill the process as it would have without us.
    pub fn watch(status: PathBuf) {
        const SIGNALS: [libc::c_int; 3] = [libc::SIGTERM, libc::SIGINT, libc::SIGHUP];
        let handler = note as extern "C" fn(libc::c_int) as libc::sighandler_t;
        for s in SIGNALS {
            // SAFETY: `note` only stores an atomic, which is async-signal-safe.
            unsafe {
                if libc::signal(s, handler) == libc::SIG_IGN {
                    libc::signal(s, libc::SIG_IGN); // an ignored signal stays ignored (nohup and SIGHUP)
                }
            }
        }
        let spawned = std::thread::Builder::new().name("signals".into()).spawn(move || loop {
            let s = RECEIVED.load(Ordering::SeqCst);
            if s != 0 {
                let name = match s {
                    libc::SIGTERM => "SIGTERM",
                    libc::SIGINT => "SIGINT",
                    _ => "SIGHUP",
                };
                super::mark_interrupted(&status, &format!("interrupted by {name}"));
                // SAFETY: plain libc calls; the default action of these signals ends the process.
                unsafe {
                    libc::signal(s, libc::SIG_DFL);
                    libc::raise(s);
                }
                std::process::exit(128 + s); // not reached
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        });
        if spawned.is_err() {
            // without the thread nothing would end the process: back to the default action
            for s in SIGNALS {
                // SAFETY: restores the default disposition.
                unsafe { libc::signal(s, libc::SIG_DFL) };
            }
        }
    }
}

fn dispatch(
    args: RunArgs,
    params: Params,
    mesh: TetMesh,
    mesh_name: String,
    transform: normalize::Transform,
    bids: Option<BidsRun>,
) -> Result<()> {
    match args.backend.resolve() {
        BackendKind::Auto => unreachable!("resolved above"),
        #[cfg(feature = "wgpu")]
        BackendKind::Wgpu => {
            let device = Device::wgpu(DeviceKind::DefaultDevice);
            run_on(args, params, mesh, mesh_name, transform, bids, device, "f32")
        }
        #[cfg(not(feature = "wgpu"))]
        BackendKind::Wgpu => bail!("built without the wgpu feature"),
        #[cfg(feature = "cuda")]
        BackendKind::Cuda => {
            let device = Device::cuda(0);
            run_on(args, params, mesh, mesh_name, transform, bids, device, "f32")
        }
        #[cfg(not(feature = "cuda"))]
        BackendKind::Cuda => bail!("built without the cuda feature (cargo build --release --features cuda)"),
        BackendKind::Ndarray => {
            #[allow(deprecated)] // burn-ndarray is deprecated since Burn 0.22 (Device::flex() replaces it)
            let mut device = Device::ndarray();
            device
                .configure(FloatDType::F64)
                .map_err(|e| anyhow::anyhow!("NdArray in f64: {e:?}"))?;
            run_on(args, params, mesh, mesh_name, transform, bids, device, "f64")
        }
    }
}

/// A run written as a BIDS derivative (gyroxide#3, guioxide `docs/donnees.md` section 4).
struct BidsRun {
    dir: PathBuf,
    /// `sub-X[_ses-Y]`.
    prefix: String,
    hemi: char,
    status_path: PathBuf,
    status: Status,
    sequence: SequenceWriter,
    /// Last step whose surface is in sequence.tsv.
    last_written: Option<usize>,
}

impl BidsRun {
    fn create(args: &RunArgs, params: &Params) -> Result<Self> {
        let root = args.bids.as_deref().expect("--bids");
        let participant = args.participant.as_deref().context("--bids needs --participant")?;
        let label = args.label.as_deref().context("--bids needs --label")?;
        surfoxide_io::bids::check_label(label).map_err(|e| anyhow::anyhow!("--label: {e}"))?;
        let mesh = args
            .mesh
            .as_deref()
            .context("--bids needs --mesh (initial state; the default .vtu of surfoxide awaits surfoxide#3)")?;
        // read first: a missing checkpoint must stop the run before anything is written
        let resumed = args.resume.as_deref().map(checkpoint_state).transpose()?;
        let d = surfoxide_io::bids::derivative_dir(
            root,
            args.output_dir.as_deref(),
            gyroxide_io::PIPELINE,
            participant,
            args.session.as_deref(),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let dir = d.anat.join(format!("{}{label}", contrat::PREFIXE_DOSSIER_RUN));
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        gyroxide_io::ecrire_dataset_description(
            &d.pipeline,
            &gyroxide_io::Generator {
                name: "gyroxide run".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                commit: option_env!("GYROXIDE_COMMIT").map(str::to_string),
                command_line: Some(std::env::args().collect::<Vec<_>>().join(" ")),
            },
        )?;
        // config.toml: the complete parameters (preset + overrides) and the initial state.
        let initial = relative_path(&dir, mesh)?;
        let config = format!(
            "# gyroxide run --label {label}: complete parameters (preset + overrides).\n\
             # initial_state: initial mesh, relative to this run directory.\n\
             initial_state = {}\n\n{}",
            toml_string(&initial),
            params.to_toml()?
        );
        std::fs::write(dir.join(contrat::FICHIER_CONFIG), config)?;
        let status_path = dir.join(contrat::FICHIER_STATUS);
        let status = Status {
            state: State::Running,
            step: Some(0),
            total_steps: None,
            started: Some(gyroxide_io::now_iso8601()),
            updated: Some(gyroxide_io::now_iso8601()),
            message: None,
        };
        gyroxide_io::ecrire_status(&status_path, &status)?;
        let sequence_path = dir.join(contrat::FICHIER_SEQUENCE);
        let (sequence, kept) = match resumed {
            Some((step, _)) => SequenceWriter::resume(&sequence_path, step as u64)?,
            None => (SequenceWriter::create(&sequence_path)?, Vec::new()),
        };
        if let Some((step, _)) = resumed {
            println!("  sequence.tsv: {} surface(s) kept up to step {step}", kept.len());
        }
        Ok(Self {
            dir,
            prefix: d.prefix,
            hemi: args.hemi.letter(),
            status_path,
            status,
            sequence,
            last_written: kept.last().map(|r| r.step as usize),
        })
    }

    fn update_status(&mut self, state: State, step: usize) -> Result<()> {
        self.status.state = state;
        self.status.step = Some(step as u64);
        self.status.updated = Some(gyroxide_io::now_iso8601());
        Ok(gyroxide_io::ecrire_status(&self.status_path, &self.status)?)
    }

    /// Writes the pial and white surfaces of a snapshot and its line of sequence.tsv.
    fn write_surface(&mut self, surface: &SurfaceOut, white: &WhiteOut, params: &Params, s: &Snapshot) -> Result<()> {
        let g = &s.diagnostics;
        let (step, t) = (g.step, g.t);
        let file = gyroxide_io::surface_name(&self.prefix, self.hemi, step as u64);
        let v = surface.write_gifti(&self.dir.join(&file), &s.x)?;
        let wfile = gyroxide_io::white_surface_name(&self.prefix, self.hemi, step as u64);
        white.write(params, t, &s.x, &self.dir.join(wfile))?;
        if self.last_written == Some(step) {
            // first step after --resume: its line was kept
            return Ok(());
        }
        self.sequence.append(&SequenceRow {
            step: step as u64,
            time: Some(t),
            ga_weeks: params.schedule.ga_weeks(t),
            file,
            gi: gyroxide_io::gi(&v, surface.faces()),
            energy: Some(g.elastic),
            n_contacts: Some(g.n_contacts as u64),
        })?;
        self.last_written = Some(step);
        Ok(())
    }
}

/// `path` relative to the directory `from` (both made absolute).
fn relative_path(from: &std::path::Path, path: &std::path::Path) -> Result<String> {
    let from = std::fs::canonicalize(from)?;
    let to = std::fs::canonicalize(path).with_context(|| format!("reading {}", path.display()))?;
    let (a, b): (Vec<_>, Vec<_>) = (from.components().collect(), to.components().collect());
    let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let mut rel = PathBuf::new();
    for _ in common..a.len() {
        rel.push("..");
    }
    for c in &b[common..] {
        rel.push(c);
    }
    Ok(rel.to_string_lossy().into_owned())
}

/// A TOML basic string.
fn toml_string(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Prints diagnostics, writes the surfaces and forwards to the NPY writer.
struct Outputs<'a> {
    args: &'a RunArgs,
    params: &'a Params,
    mesh: &'a TetMesh,
    surface: &'a SurfaceOut,
    white: &'a WhiteOut<'a>,
    bids: Option<BidsRun>,
    npy: Option<NpyTraceWriter>,
    start: Instant,
}

impl TraceSink for Outputs<'_> {
    fn wants(&self, step: usize) -> bool {
        let every = |n: usize| n > 0 && step.is_multiple_of(n);
        every(self.args.print_every)
            || every(self.args.surface_every)
            || every(self.args.vtk_every)
            || self.npy.as_ref().is_some_and(|w| w.wants(step))
    }
    fn record(&mut self, s: &Snapshot) -> std::io::Result<()> {
        let g = &s.diagnostics;
        let every = |n: usize| n > 0 && g.step.is_multiple_of(n);
        if !g.elastic.is_finite() || s.x.iter().flatten().any(|v| !v.is_finite()) {
            if let Some(b) = &mut self.bids {
                // keep the step reached in status.json (marked failed by the caller)
                let _ = b.update_status(State::Running, g.step);
            }
            return Err(std::io::Error::other(format!("non-finite state at step {}", g.step)));
        }
        if every(self.args.print_every) {
            println!(
                "{:>9} {:>9.4} {:>11.4e} {:>11.4e} {:>9.4} {:>9.4} {:>8.4} {:>8.4} {:>6}   {:.1}s",
                g.step,
                g.t,
                g.kinetic,
                g.elastic,
                g.area,
                g.volume,
                g.span_x,
                g.span_y,
                g.n_inverted,
                self.start.elapsed().as_secs_f64()
            );
        }
        if every(self.args.surface_every) {
            match &mut self.bids {
                Some(b) => b
                    .write_surface(self.surface, self.white, self.params, s)
                    .map_err(std::io::Error::other)?,
                None => {
                    self.surface
                        .write_gifti(&self.args.out.join(format!("surface_{:07}.surf.gii", g.step)), &s.x)
                        .map_err(std::io::Error::other)?;
                    self.white
                        .write(
                            self.params,
                            g.t,
                            &s.x,
                            &self.args.out.join(format!("white_{:07}.surf.gii", g.step)),
                        )
                        .map_err(std::io::Error::other)?;
                }
            }
        }
        if let Some(b) = &mut self.bids {
            if every(self.args.print_every) || every(self.args.surface_every) {
                b.update_status(State::Running, g.step).map_err(std::io::Error::other)?;
            }
        }
        if every(self.args.vtk_every) {
            vtk::write_surface(
                self.args.out.join(format!("surface_{:07}.vtk", g.step)),
                self.mesh,
                &s.x,
                &[],
            )?;
        }
        if let Some(w) = &mut self.npy {
            if w.wants(g.step) {
                w.record(s)?;
            }
        }
        Ok(())
    }
    fn finish(&mut self) -> std::io::Result<()> {
        self.npy.as_mut().map_or(Ok(()), |w| w.finish())
    }
}

/// Writes the state in `<dir>.tmp`, then puts it in place of `dir`. A state with a non-finite value is refused,
/// so that the last usable checkpoint stays in place.
fn save_checkpoint(sim: &Simulation, dir: &std::path::Path) -> Result<()> {
    use gyroxide_validate::npy;
    let (x, v, g) = (sim.positions(), sim.v.to_rows(), sim.growth_state());
    if x.iter().chain(&v).flatten().chain(&g).any(|c| !c.is_finite()) {
        bail!(
            "non-finite state at step {}: checkpoint not written, {} left as it was",
            sim.step,
            dir.display()
        );
    }
    let tmp = dir.with_extension("tmp");
    std::fs::create_dir_all(&tmp)?;
    npy::write_rows3(tmp.join("x.npy"), &x)?;
    npy::write_rows3(tmp.join("v.npy"), &v)?;
    npy::write_f64(tmp.join("growth_prev.npy"), &[g.len()], &g)?;
    std::fs::write(
        tmp.join("state.json"),
        serde_json::json!({ "step": sim.step, "t": sim.t }).to_string(),
    )?;
    if dir.exists() {
        std::fs::remove_dir_all(dir)?;
    }
    std::fs::rename(&tmp, dir)?;
    Ok(())
}

/// Step and time of a checkpoint.
fn checkpoint_state(dir: &std::path::Path) -> Result<(usize, f64)> {
    let state_path = dir.join("state.json");
    let state: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&state_path).with_context(|| format!("reading {}", state_path.display()))?,
    )?;
    let step = state["step"].as_u64().context("checkpoint step")? as usize;
    let t = state["t"].as_f64().context("checkpoint t")?;
    Ok((step, t))
}

fn load_checkpoint(sim: &mut Simulation, dir: &std::path::Path) -> Result<(usize, f64)> {
    use gyroxide_validate::npy;
    let (step, t) = checkpoint_state(dir)?;
    let x = npy::read(dir.join("x.npy"))?.rows3().context("x.npy")?;
    let v = npy::read(dir.join("v.npy"))?.rows3().context("v.npy")?;
    let g = npy::read(dir.join("growth_prev.npy"))?.data;
    if x.len() != sim.mesh.n_nodes() || g.len() != sim.mesh.n_tets() {
        bail!("checkpoint does not match the mesh");
    }
    sim.restore(&x, &v, &g, t, step);
    Ok((step, t))
}

#[allow(clippy::too_many_arguments)]
fn run_on(
    args: RunArgs,
    params: Params,
    mesh: TetMesh,
    mesh_name: String,
    transform: normalize::Transform,
    bids: Option<BidsRun>,
    device: Device,
    precision: &str,
) -> Result<()> {
    let backend = format!("{device:?}");
    std::fs::create_dir_all(&args.out)?;
    if bids.is_none() {
        // (in BIDS mode the parameters are in config.toml)
        std::fs::write(args.out.join("params.toml"), params.to_toml()?)?;
    }
    let (emin, emean, emax) = mesh.surface_edge_stats();
    println!("gyroxide | preset '{}' | mesh {mesh_name}", params.name);
    println!(
        "  {} nodes, {} tets, {} faces | surface edges min {emin:.4} mean {emean:.4} max {emax:.4} | a = {}",
        mesh.n_nodes(),
        mesh.n_tets(),
        mesh.n_faces(),
        params.dynamics.mesh_spacing
    );
    println!(
        "  dt = {:.4e}, {} steps for t in [{}, {}] | backend {} ({precision})",
        params.dt(),
        params.n_steps(),
        params.dynamics.t_start,
        params.dynamics.t_end,
        backend
    );

    let npy = if args.trace_every > 0 {
        let meta = TraceMeta {
            code: format!("gyroxide {}", env!("CARGO_PKG_VERSION")),
            preset: params.name.clone(),
            mesh: mesh_name.clone(),
            n_nodes: mesh.n_nodes(),
            n_tets: mesh.n_tets(),
            dt: params.dt(),
            precision: precision.into(),
            notes: String::new(),
        };
        let mut w = NpyTraceWriter::create(args.out.join("trace"), args.trace_every, &meta)?;
        w.from = args.trace_from;
        Some(w)
    } else {
        None
    };

    let t0 = Instant::now();
    let mut sim = Simulation::new(mesh.clone(), params.clone(), device)?;
    let mut nodal = None;
    if let gyroxide_model::Schedule::Nodal { a, h, tensor, core, .. } = &sim.params.schedule {
        let read = |path: &str| -> Result<Vec<f64>> {
            let arr = gyroxide_validate::npy::read(path).with_context(|| format!("reading {path}"))?;
            Ok(arr.data)
        };
        let (va, vh) = (read(a)?, read(h)?);
        let table = gyroxide_model::NodalTable::new(&sim.params.schedule, &va, &vh, mesh.n_nodes())
            .map_err(|e| anyhow::anyhow!(e))?;
        let table = match tensor {
            Some(path) => {
                println!("  anisotropic growth tensors: {path}");
                table
                    .with_tensor(&sim.params.schedule, &read(path)?)
                    .map_err(|e| anyhow::anyhow!(e))?
            }
            None => table,
        };
        let table = match core {
            Some(path) => {
                println!("  growth tensors of the core: {path}");
                table.with_core(&read(path)?).map_err(|e| anyhow::anyhow!(e))?
            }
            None => table,
        };
        println!(
            "  nodal schedule: {} knots x {} nodes ({a}, {h})",
            table.t.len(),
            mesh.n_nodes()
        );
        nodal = Some(table.clone());
        sim.set_nodal_table(table);
    }
    println!("  setup {:.2}s", t0.elapsed().as_secs_f64());
    println!(
        "{:>9} {:>9} {:>11} {:>11} {:>9} {:>9} {:>8} {:>8} {:>6}",
        "step", "t", "Uk", "Ue", "area", "volume", "dx", "dy", "ninv"
    );

    if let Some(dir) = &args.resume {
        let (step, t) = load_checkpoint(&mut sim, dir)?;
        println!("  resumed from {} at step {step}, t = {t:.4}", dir.display());
    }

    let surface = SurfaceOut::new(&mesh, transform, args.hemi == Hemi::L);
    let white = WhiteOut {
        interface: white::Interface::new(sim.host.d2s.clone(), nodal.as_ref()),
        mesh: &mesh,
        transform,
        left: args.hemi == Hemi::L,
    };
    let start = Instant::now();
    let step0 = sim.step; // > 0 after --resume
    let stop = args.steps.map(|n| sim.step.saturating_add(n));
    let mut bids = bids;
    if let Some(b) = &mut bids {
        b.status.total_steps = Some(stop.unwrap_or(sim.params.n_steps()).min(sim.params.n_steps()) as u64);
        b.update_status(State::Running, sim.step)?;
    }
    let mut out = Outputs {
        args: &args,
        params: &params,
        mesh: &mesh,
        surface: &surface,
        white: &white,
        bids,
        npy,
        start,
    };
    while !sim.done() && stop.is_none_or(|s| sim.step < s) {
        sim.run(next_chunk(sim.step, stop, args.checkpoint_every), &mut out)?;
        if args.checkpoint_every > 0 && sim.step.is_multiple_of(args.checkpoint_every) {
            save_checkpoint(&sim, &args.out.join("checkpoint"))?;
        }
    }
    if args.checkpoint_every > 0 && !sim.step.is_multiple_of(args.checkpoint_every) {
        // Last state (t_end is generally not a multiple of the checkpoint period).
        save_checkpoint(&sim, &args.out.join("checkpoint"))?;
    }
    let x = sim.positions(); // also synchronises the device queue
    let el = start.elapsed().as_secs_f64();
    if x.iter().flatten().any(|v| !v.is_finite()) {
        bail!("non-finite positions at step {}", sim.step);
    }
    match &mut out.bids {
        Some(b) => {
            if b.last_written != Some(sim.step) {
                // Final state, after the last update: diagnosed without advancing.
                b.write_surface(&surface, &white, &params, &sim.snapshot_now())?;
            }
            b.update_status(State::Done, sim.step)?;
        }
        None => {
            surface.write_gifti(&args.out.join("surface_final.surf.gii"), &x)?;
            white.write(&params, sim.t, &x, &args.out.join("white_final.surf.gii"))?;
        }
    }
    if args.vtk_every > 0 {
        vtk::write_surface(args.out.join("surface_final.vtk"), &mesh, &x, &[])?;
    }
    println!(
        "done: {} steps, t = {:.4}, {:.2}s ({:.3} ms/step), {} contact rebuilds, {} candidate pairs",
        sim.step,
        sim.t,
        el,
        1e3 * el / (sim.step - step0).max(1) as f64,
        sim.n_rebuilds,
        sim.n_contact_pairs()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--resume` without `--steps` nor `--checkpoint-every` used to ask for `step + usize::MAX` steps: the
    /// sum wrapped and the run never advanced.
    #[test]
    fn chunk_of_the_main_loop() {
        assert_eq!(next_chunk(0, None, 0), None);
        assert_eq!(next_chunk(40, None, 0), None);
        assert_eq!(next_chunk(40, Some(60), 0), Some(20));
        assert_eq!(next_chunk(40, None, 25), Some(10));
        assert_eq!(next_chunk(40, Some(45), 25), Some(5));
        assert_eq!(next_chunk(50, Some(usize::MAX), 25), Some(25));
        assert_eq!(next_chunk(60, Some(60), 0), Some(0));
    }

    #[test]
    fn interrupted_run_is_marked_failed_once() {
        let root = std::env::temp_dir().join(format!("gyroxide-interrupted-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("status.json");
        let mut st = Status {
            state: State::Running,
            step: Some(120),
            total_steps: Some(400),
            started: Some("2026-12-25T10:00:00Z".into()),
            updated: None,
            message: None,
        };
        gyroxide_io::ecrire_status(&path, &st).unwrap();
        mark_interrupted(&path, "interrupted by SIGTERM");
        let read = gyroxide_io::lire_status(&path).unwrap();
        assert_eq!(
            (read.state, read.step, read.total_steps),
            (State::Failed, Some(120), Some(400))
        );
        assert_eq!(read.message.as_deref(), Some("interrupted by SIGTERM"));
        // a finished run stays done
        st.state = State::Done;
        gyroxide_io::ecrire_status(&path, &st).unwrap();
        mark_interrupted(&path, "interrupted by SIGTERM");
        assert_eq!(gyroxide_io::lire_status(&path).unwrap().state, State::Done);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A diverged state never replaces the last usable checkpoint.
    #[test]
    #[allow(deprecated)] // burn-ndarray is deprecated since Burn 0.22 (Device::flex() replaces it)
    fn non_finite_state_keeps_the_previous_checkpoint() {
        let root = std::env::temp_dir().join(format!("gyroxide-checkpoint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("checkpoint");
        let mesh = gyroxide_mesh::generate::voxel_ball(3, 1.0);
        let params = gyroxide_model::presets::Preset::Tallinen2016.params();
        let mut sim = Simulation::new(mesh, params, Device::ndarray()).unwrap();
        save_checkpoint(&sim, &dir).unwrap();
        let (x, v, g) = (sim.positions(), sim.v.to_rows(), sim.growth_state());
        let mut bad_x = x.clone();
        bad_x[0][1] = f64::NAN;
        let mut bad_v = v.clone();
        bad_v[2][0] = f64::INFINITY;
        let mut bad_g = g.clone();
        bad_g[1] = f64::NAN;
        for (x, v, g) in [(&bad_x, &v, &g), (&x, &bad_v, &g), (&x, &v, &bad_g)] {
            sim.restore(x, v, g, 0.5, 100);
            let e = save_checkpoint(&sim, &dir).unwrap_err().to_string();
            assert!(e.contains("non-finite state at step 100"), "{e}");
        }
        assert_eq!(
            load_checkpoint(&mut sim, &dir).unwrap().0,
            0,
            "the first checkpoint is still there"
        );
        assert_eq!(sim.positions(), x);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// `auto` picks CUDA only when built with it and an NVIDIA driver is loaded, else wgpu; explicit choices are kept.
    #[test]
    fn auto_backend_resolves_to_the_fastest_available() {
        let expected = if cfg!(feature = "cuda") && nvidia_driver() {
            "cuda"
        } else if cfg!(feature = "wgpu") {
            "wgpu"
        } else {
            "ndarray"
        };
        let name = |b: BackendKind| b.to_possible_value().unwrap().get_name().to_string();
        assert_eq!(name(BackendKind::Auto.resolve()), expected);
        for b in [BackendKind::Wgpu, BackendKind::Cuda, BackendKind::Ndarray] {
            assert_eq!(name(b.resolve()), name(b));
        }
    }
}
