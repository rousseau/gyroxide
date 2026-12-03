#!/usr/bin/env python3
"""Bras estimé réinitialisé (E70) : report de la croissance ajustée sur une semaine connue vers la semaine prédite.

    python3 tools/report_fit.py <dossier w-1 (week_reset.py --growth-week)> <theta_final.npy de l'ajustement> <nom>

L'ajustement de la semaine connue (w-2 -> w-1, `adjoint_week` sur le maillage de l'atlas w-2) rend theta = (a par sommet
de surface, puis les coefficients de la loi de champs). Les 32 492 sommets de surface de l'atlas se correspondent d'une
semaine à l'autre : la table a du maillage de w-1 prend a ajusté au sommet propriétaire de chaque nœud (prep/owner.npy,
comme `adjoint_week` pour theta), au nœud de temps t = 1 ; h et le cœur restent ceux de `week_reset.py --growth-week`
(reportés de la semaine connue). Écrit <dossier>/mesh_s.nodal_a.<nom>.npy et <dossier>/config_<nom>.toml ; les
coefficients des champs passent par `--fields-init <theta_final.npy>` d'`adjoint_week`.
"""
import sys
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    d, theta_path, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    owner = np.load(d / "prep" / "owner.npy").astype(int)
    na = int(owner.max()) + 1
    theta = np.load(theta_path)
    assert len(theta) >= na, f"{theta_path} : {len(theta)} valeurs, au moins {na} attendues"
    table = d / "mesh_s.nodal_a.npy"
    a = np.load(table)
    assert a.shape == (2, len(owner)), f"{table} : forme {a.shape}"
    new = a.copy()
    new[1] = theta[:na][owner]
    out = d / f"mesh_s.nodal_a.{name}.npy"
    np.save(out, new)
    cfg = (d / "config.toml").read_text()
    old = f'"{table}"'
    assert old in cfg, f"{old} absent de {d / 'config.toml'}"
    (d / f"config_{name}.toml").write_text(cfg.replace(old, f'"{out}"'))
    print(f"a reporté ({theta_path}) : médiane {np.median(new[1][:na]):.4f} (mesurée reportée {np.median(a[1][:na]):.4f}), "
          f"min {new[1].min():.3f}, max {new[1].max():.3f} ; {d / f'config_{name}.toml'}")


if __name__ == "__main__":
    main()
