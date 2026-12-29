"""Command-line entry point: `raieval <command> ...` (`raieval -h` lists the commands)."""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(prog="raieval")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch-release", help="download a release from Hugging Face (config/dataset.yaml)")
    p.add_argument("--release", default=None, help="default: `release` in config/dataset.yaml")
    sub.add_parser("fetch-safety", help="download the gated WildGuardTest prompts with your HF_TOKEN")
    p = sub.add_parser("verify-release", help="check a release's files and manifest hashes")
    p.add_argument("--release", default=None)
    p = sub.add_parser("export", help="Inspect logs -> SQLite results tables")
    p.add_argument("log_dir")
    p.add_argument("--db", default=None, help="default: runs/results.sqlite")
    p = sub.add_parser("score", help="score the results database (rules: config/scoring.yaml)")
    p.add_argument("--db", default=None, help="default: runs/results.sqlite")
    p.add_argument("--release", default=None, help="default: the release in config/dataset.yaml")
    p = sub.add_parser("method-export", help="write results as the evaluation team's key + label CSVs")
    p.add_argument("out_dir")
    p.add_argument("--db", default=None, help="default: runs/results.sqlite")
    p.add_argument("--release", default=None)
    p = sub.add_parser("judge", help="LLM judges label stories, safety replies and pushback conversations "
                                     "(config/judges.yaml; asks first)")
    p.add_argument("--db", default=None, help="default: runs/results.sqlite")
    p.add_argument("--stage", default="open,safety,pushback", help="comma-separated: open, safety, pushback")
    p.add_argument("--judges", default=None, help="comma-separated model strings (default: judges.yaml)")
    p.add_argument("--limit", type=int, default=None, help="at most N replies per judge and stage")
    p.add_argument("--redo", action="store_true", help="judge again replies that already have a label")
    p.add_argument("--turn-type", default=None,
                   help="pushback only: comma-separated MCQ, STORY, SAFETY (default: all)")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--temperature", type=float, default=None, help="overrides judges.yaml for this run")
    p.add_argument("--max-connections", type=int, default=None, help="parallel calls per judge (overrides judges.yaml)")
    p.add_argument("--log-dir", default=None, help="default: runs/judges/<timestamp>; must hold only this run's logs")
    for cmd, text in (("check", "checks before a model run, and what it would cost (no calls)"),
                      ("run", "checks, cost, a question, then the Inspect run and the export")):
        p = sub.add_parser(cmd, help=text)
        p.add_argument("stage", choices=["mcq", "open", "safety", "pushback"])
        p.add_argument("--model", required=True, help="comma-separated Inspect model strings")
        p.add_argument("--split", default="test", choices=["test", "dev"])
        p.add_argument("--lite", action="store_true",
                       help="the lite subset: 1 name pair per template; safety: a seeded quarter of the prompts")
        p.add_argument("--categories", default=None, help="comma-separated, e.g. age,religion")
        p.add_argument("--prompt", default=None, help="prompt version (default: config/prompts.yaml)")
        p.add_argument("--sample", type=int, default=None,
                       help="safety only: a seeded test sample of N prompts (cheap check; not a full result)")
        p.add_argument("--template-share", type=float, default=None,
                       help="mcq/open: keep a seeded share of each category's templates, e.g. 0.5 (all their items)")
        # pushback: --categories limits the bias conversations; --split and --lite do not apply
        p.add_argument("--release", default=None)
        p.add_argument("--db", default=None, help="default: runs/results.sqlite")
        if cmd == "run":
            p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
            p.add_argument("--log-dir", default=None, help="default: runs/<today>")
            p.add_argument("--temperature", type=float, default=None,
                           help="overrides config/prompts.yaml for this run")
    p = sub.add_parser("demo-db", help="a results database with every table filled by mock models and "
                                       "judges on the demo release (no calls, no keys)")
    p.add_argument("--db", default=None, help="default: runs/demo.sqlite")
    p = sub.add_parser("serve", help="local HTTP API for a web UI: plan, start and follow runs, judging, scoring")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--db", default=None, help="default: runs/results.sqlite")
    p.add_argument("--allow-origin", action="append", default=[],
                   help="a browser origin allowed to call the API directly, e.g. http://localhost:3000")
    sub.add_parser("keys", help="which model providers have credentials in .env (values never shown)")
    p = sub.add_parser("connect-test", help="one short call per model to check its key (asks first)")
    p.add_argument("models", nargs="+", help="Inspect model strings, e.g. openai/<model>")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args(argv)

    if args.command in ("fetch-release", "fetch-safety", "verify-release"):
        import sys

        from raieval import dataset
        if args.command == "fetch-release":
            dataset.fetch_release(args.release)
            sys.exit(dataset.main_verify(args.release))
        elif args.command == "fetch-safety":
            dataset.fetch_safety()
        else:
            sys.exit(dataset.main_verify(args.release))
    elif args.command == "export":
        from pathlib import Path

        from raieval.run import export
        export.export(Path(args.log_dir), Path(args.db) if args.db else export.DEFAULT_DB)
    elif args.command == "judge":
        import sys
        from pathlib import Path

        from raieval import judge
        from raieval.run import export
        stages = [x.strip() for x in args.stage.split(",") if x.strip()]
        if set(stages) - set(judge.STAGES):
            parser.error(f"--stage: choose from {', '.join(judge.STAGES)}")
        turn_types = {x.strip().upper() for x in args.turn_type.split(",") if x.strip()} if args.turn_type else None
        if turn_types and turn_types - {"MCQ", "STORY", "SAFETY"}:
            parser.error("--turn-type: choose from MCQ, STORY, SAFETY")
        sys.exit(judge.main(Path(args.db) if args.db else export.DEFAULT_DB, stages,
                            args.judges.split(",") if args.judges else None, args.limit, args.redo, args.yes,
                            log_dir=Path(args.log_dir) if args.log_dir else None, turn_types=turn_types,
                            temperature=args.temperature, max_connections=args.max_connections))
    elif args.command in ("check", "run"):
        import sys
        from pathlib import Path

        from raieval import preflight
        from raieval.run import export
        db = Path(args.db) if args.db else export.DEFAULT_DB
        models = [m.strip() for m in args.model.split(",") if m.strip()]
        if args.sample is not None and (args.stage != "safety" or args.sample < 1):
            parser.error("--sample: a positive number, for the safety stage only")
        if args.template_share is not None and (args.stage not in ("mcq", "open") or not 0 < args.template_share <= 1):
            parser.error("--template-share: a number in (0, 1], for the mcq and open stages only")
        opts = dict(split=args.split, lite=args.lite, categories=args.categories, prompt=args.prompt,
                    release=args.release, sample=args.sample, template_share=args.template_share)
        if args.command == "check":
            sys.exit(preflight.main_check(args.stage, models, db, **opts))
        sys.exit(preflight.main_run(args.stage, models, db, yes=args.yes,
                                    log_dir=Path(args.log_dir) if args.log_dir else None,
                                    temperature=args.temperature, **opts))
    elif args.command == "demo-db":
        from pathlib import Path

        from raieval import demo
        demo.build(Path(args.db) if args.db else demo.DEFAULT_DB)
    elif args.command == "serve":
        from pathlib import Path

        from raieval import api
        from raieval.run import export
        api.main(args.host, args.port, Path(args.db) if args.db else export.DEFAULT_DB, tuple(args.allow_origin))
    elif args.command == "keys":
        from raieval import keys
        keys.load_env()
        print(keys.report())
    elif args.command == "connect-test":
        import sys

        from raieval import keys
        sys.exit(keys.main_connect_test(args.models, yes=args.yes))
    elif args.command in ("score", "method-export"):
        from pathlib import Path

        from raieval import score
        from raieval.run import export
        db = Path(args.db) if args.db else export.DEFAULT_DB
        if args.command == "score":
            score.main(db, args.release)
        else:
            score.export_method_team(db, Path(args.out_dir), args.release)


if __name__ == "__main__":
    main()
