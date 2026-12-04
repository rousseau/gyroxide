#!/bin/sh
# Week-by-week chain of whole-hemisphere fits (adjoint_week), from a fit of week W0 to week W1:
# each week starts from the previous fitted state moved by the reference-chain displacement, with
# the growth correction carried (tools/chain_week.py), and is fitted with the same options.
# With LAW=1 the field law of the previous fit is carried too: its coefficients start the next
# week (--fields-init) and its depth maps are those of the atlas one week earlier (predictive);
# --freeze-fields among the extra options keeps the coefficients fixed. With MAPS=self the depth maps
# of each week are those of the model's own start state (tools/self_maps.py), not the atlas ones;
# with MAPS=both the law has both: the atlas maps of a fixed week PREP (prepattern, default 26) and
# the model's own maps (feedback), five maps per field (d30, d3o of each, constant); with MAPS=prep
# only the atlas maps of the fixed week PREP (prediction horizon of a prepattern).
# RELAX=n: damped steps before Newton at every trial equilibrium (late weeks: RELAX=300 with
# --newton-cg 600 --force-tol 5e-5 --ls-tol 3e-3 among the extra options).
# MESH (défaut : maillage gauche scindé) et LAWDIR (défaut data/full/law) : autre hémisphère (E34).
# DATA=data/full_<x> (tools/make_full.py, config configs/mu_test/mu2_full_<x>.toml): other inputs, fits
# in OUTD (default out/full); CFGDIR (défaut configs/mu_test) : dossier des configurations, celle de base
# mu2_<DATA>.toml lue et les reports mu2_<DATA>_carry_<name><SG>.toml écrits (tools/chain_week.py) ; NEWTON (default 40) and RELAX0 (default 3000): Newton iterations and
# damped steps before the start equilibrium.
#   [LAW=1] tools/full_chain.sh <name> <first fitted run (week W0)> W0 W1 [extra adjoint_week options]
# (extra options are split on spaces: no spaces inside an option value)
set -e
NAME=$1; RUN=$2; W0=$3; W1=$4; shift 4
EXTRA="$*"
BIN=${BIN:-target/mu/adjoint_week_law2}
L=${LAWDIR:-data/full/law}   # cartes de la loi (autre hémisphère : LAWDIR=data/full_right/law)
MESH=${MESH:-data/meshes/w21_left_610k_s.mesh}
D=${DATA:-data/full}
CFGDIR=${CFGDIR:-configs/mu_test}
export CFGDIR
PREV=${PREV0:-}  # PREV0: carry name of the first run when resuming a chain
w=$W0
while [ $w -lt $W1 ]; do
    n=$((w + 1))
    python3 tools/chain_week.py $D $w $RUN ${NAME}$n $PREV
    OUT=${OUTD:-out/full}/fit${n}_$NAME
    LAWOPT=""
    if [ "${LAW:-0}" = 1 ]; then
        LAWOPT="--fit-fields c,k --field-band 50 --cg 600 --fields-init $RUN/theta_final.npy \
--field-law $L/basis_d30_w${w}_s100.npy,$L/basis_d3o_w${w}_s100.npy,$L/basis_one_s100.npy"
        if [ "${MAPS:-atlas}" = prep ]; then
            P=${PREP:-26}
            LAWOPT="--fit-fields c,k --field-band 50 --cg 600 --fields-init $RUN/theta_final.npy \
--field-law $L/basis_d30_w${P}_s100.npy,$L/basis_d3o_w${P}_s100.npy,$L/basis_one_s100.npy"
        fi
        if [ "${MAPS:-atlas}" = both ]; then
            M=$L/basis_self_${NAME}$n
            P=${PREP:-26}
            python3 tools/self_maps.py $D/ckpt_w${n}_from_${NAME}$n/x.npy $n $M
            LAWOPT="--fit-fields c,k --field-band 50 --cg 600 --fields-init $RUN/theta_final.npy \
--field-law $L/basis_d30_w${P}_s100.npy,$L/basis_d3o_w${P}_s100.npy,${M}_d30_s100.npy,${M}_d3o_s100.npy,$L/basis_one_s100.npy"
        fi
        if [ "${MAPS:-atlas}" = self ]; then
            M=$L/basis_self_${NAME}$n
            python3 tools/self_maps.py $D/ckpt_w${n}_from_${NAME}$n/x.npy $n $M
            LAWOPT="--fit-fields c,k --field-band 50 --cg 600 --fields-init $RUN/theta_final.npy \
--field-law ${M}_d30_s100.npy,${M}_d3o_s100.npy,$L/basis_one_s100.npy"
        fi
    fi
    # shellcheck disable=SC2086
    $BIN $CFGDIR/mu2_$(basename $D)_carry_${NAME}$n.toml $MESH \
        $D/ckpt_w${n}_from_${NAME}$n $D/prep/w$n $OUT \
        --absolute --multiscale 10:30,0:30 --cumulative --theta0-table --relax ${RELAX:-0} --relax0 ${RELAX0:-3000} \
        --newton ${NEWTON:-40} --min-growth 0 --max-step 0.05 --w-vertex 1 --w-normal 1 --w-lap 1 --w-area 0.5 \
        --growth-band 0.5 $LAWOPT $EXTRA 2>&1 | tee $OUT.log | grep -E "^start mm k=  0|^final mm k=  0|panicked|inverted|coefficients"
    RUN=$OUT; PREV=${NAME}$n; w=$n
done
echo "chain done"
