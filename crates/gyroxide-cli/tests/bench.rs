//! `gyroxide bench` : la sous-commande transmet ses arguments à tools/bench.py et en rend le code de sortie
//! (manifestes du dépôt valides, plan du jeu dHCP, refus d'un manifeste invalide). Sauté sans python3 >= 3.11.

use std::process::Command;

fn python_ready() -> bool {
    Command::new("python3")
        .args(["-c", "import tomllib, numpy"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn bench(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_gyroxide"))
        .arg("bench")
        .args(args)
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .output()
        .unwrap()
}

#[test]
fn bench_manifests_and_plan() {
    if !python_ready() {
        eprintln!("skipped: python3 with tomllib and numpy not available");
        return;
    }
    let ok = bench(&["--verifier", "benchmarks/dhcp.toml", "benchmarks/furet-ohsu.toml"]);
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    let plan = bench(&["benchmarks/dhcp.toml"]);
    assert!(plan.status.success());
    let text = String::from_utf8_lossy(&plan.stdout);
    assert!(text.contains("36 (t = 1.0000)"), "{text}");

    let dir = std::env::temp_dir().join(format!("gyroxide-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("faux.toml");
    std::fs::write(&bad, "[jeu]\nnom = \"x\"\n").unwrap();
    let ko = bench(&[bad.to_str().unwrap()]);
    assert_eq!(ko.status.code(), Some(2));
    let _ = std::fs::remove_dir_all(&dir);
}
