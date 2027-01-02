"""Command-line model settings shared by scripts/train.py and scripts/train_speed.py (defaults = SILVA 1.1)."""


def add_arch_args(p):
    """the 1.1 CLI settings (scripts/train.py defines the same flags itself)"""
    p.add_argument("--zc-dim", type=int, default=32)
    p.add_argument("--zd-dim", type=int, default=2)
    p.add_argument("--dec-hidden", type=int, default=256, help="hidden width of F and H (0 = linear maps; see --batch-zc-hidden)")
    p.add_argument("--reg-kl-comm", type=float, default=1e-5)
    p.add_argument("--reg-mmd-comm", type=float, default=1e-4)
    p.add_argument("--no-detach-zc-h", action="store_true", help="earlier 'v3' behaviour (H gradient reaches Enc_c)")
    p.add_argument("--batch-zc-dim", type=int, default=8, help="donor-embedding dim of B(donor, z_c); 0 = SILVA 1.0 donor term")
    p.add_argument("--no-batch-zc-ref", action="store_true", help="use g(z_c, b) without the donor-contrast centring")


def arch_kwargs(args) -> dict:
    return dict(zc_dim=args.zc_dim, zd_dim=args.zd_dim, dec_hidden=args.dec_hidden, reg_kl_comm=args.reg_kl_comm,
                reg_mmd_comm=args.reg_mmd_comm, detach_zc_in_H=not args.no_detach_zc_h, batch_zc_dim=args.batch_zc_dim,
                batch_zc_ref=not args.no_batch_zc_ref)


def add_ablation_args(p):
    """model settings beyond the 1.1 CLI (defaults = SILVA 1.1); shared with scripts/train_speed.py"""
    p.add_argument("--reg-mmd-diff", type=float, default=1e-4, help="weight of MMD on z_d (0 = off)")
    p.add_argument("--reg-kl-diff", type=float, default=1e-2, help="weight of KL(z_d || per-condition prior)")
    p.add_argument("--reg-class", type=float, default=1.0, help="weight of the z_d classifier loss (0 = off)")
    p.add_argument("--dec-type", choices=["additive", "joint"], default="additive",
                   help="joint = JointDecoder (one MLP of [z_c, z_d, donor]; no per-term shares; ignores batch-zc/interaction/detach/spec-ref)")
    p.add_argument("--no-dec-interaction", action="store_true", help="H reads z_d only (no z_c input)")
    p.add_argument("--batch-zc-hidden", type=int, default=64,
                   help="hidden width of the donor term g(e_b, z_c) (0 = linear; with the donor contrast a linear g has no z_c dependence)")
    p.add_argument("--spec-ref", action="store_true", help="training-time reference-anchored H (term = h(z_d) - h(prior mean of --spec-ref-label))")
    p.add_argument("--spec-ref-label", type=int, default=0, help="reference condition index (sorted names) for --spec-ref")


def ablation_kwargs(args) -> dict:
    return dict(reg_mmd_diff=args.reg_mmd_diff, reg_kl_diff=args.reg_kl_diff, reg_class=args.reg_class, dec_type=args.dec_type,
                dec_interaction=not args.no_dec_interaction, batch_zc_hidden=args.batch_zc_hidden, spec_ref=args.spec_ref,
                spec_ref_label=args.spec_ref_label)
