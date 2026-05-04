"""CLI entry point — start the API server or run management commands."""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description="AI Platform CLI")
    sub = parser.add_subparsers(dest="command")

    # ── serve ─────────────────────────────────────────────────
    serve_cmd = sub.add_parser("serve", help="Start the FastAPI server")
    serve_cmd.add_argument("--host", default="0.0.0.0")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--reload", action="store_true", default=True)
    serve_cmd.add_argument("--no-reload", action="store_true", default=False)

    # ── init-db ───────────────────────────────────────────────
    sub.add_parser("init-db", help="Create database tables")

    # ── ingest ────────────────────────────────────────────────
    ingest_cmd = sub.add_parser("ingest", help="Ingest a file or URL")
    ingest_cmd.add_argument("source", help="File path or URL")
    ingest_cmd.add_argument("--title", default=None)

    # ── chat ──────────────────────────────────────────────────
    chat_cmd = sub.add_parser("chat", help="Interactive chat in terminal")
    chat_cmd.add_argument("--agent", action="store_true", help="Use LangGraph agent")

    # ── train ─────────────────────────────────────────────────
    train_cmd = sub.add_parser("train", help="Fine-tune a mini model")
    train_cmd.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    train_cmd.add_argument("--data", default="training_data.jsonl")
    train_cmd.add_argument("--output", default="models/my-mini-model")
    train_cmd.add_argument("--epochs", type=int, default=3)

    # ── generate-data ─────────────────────────────────────────
    gen_cmd = sub.add_parser("generate-data", help="Generate training data from docs")
    gen_cmd.add_argument("--num-pairs", type=int, default=100)
    gen_cmd.add_argument("--output", default="training_data.jsonl")

    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        reload = args.reload and not args.no_reload
        uvicorn.run("app.main:app", host=args.host, port=args.port, reload=reload)

    elif args.command == "init-db":
        from app.db.models import init_db

        init_db()
        print("Database tables created successfully.")

    elif args.command == "ingest":
        from app.db.models import SessionLocal
        from app.ingestion.loader import ingest_file, ingest_url

        db = SessionLocal()
        try:
            if args.source.startswith(("http://", "https://")):
                result = ingest_url(db=db, url=args.source, title=args.title)
            else:
                result = ingest_file(db=db, file_path=args.source, title=args.title)
            print(f"Ingested: {result}")
        finally:
            db.close()

    elif args.command == "chat":
        from app.chains.rag_chain import query_rag
        from app.graph.agent import run_agent

        print("AI Platform Chat (type 'quit' to exit)")
        print("=" * 50)
        while True:
            try:
                question = input("\nYou: ").strip()
                if question.lower() in ("quit", "exit", "q"):
                    break
                if not question:
                    continue

                if args.agent:
                    result = run_agent(question)
                else:
                    result = query_rag(question)

                print(f"\nAI: {result['answer']}")

                if "sources" in result and result["sources"]:
                    print("\nSources:")
                    for s in result["sources"]:
                        print(f"  - {s.get('title', 'unknown')} (score: {s.get('score', 'N/A')})")

            except KeyboardInterrupt:
                break

        print("\nGoodbye!")

    elif args.command == "train":
        from app.training.fine_tune import fine_tune_model

        result = fine_tune_model(
            base_model=args.base_model,
            training_file=args.data,
            output_dir=args.output,
            epochs=args.epochs,
        )
        print(f"Training result: {result}")

    elif args.command == "generate-data":
        from app.db.models import SessionLocal
        from app.training.fine_tune import generate_training_data_from_docs, prepare_training_data

        db = SessionLocal()
        try:
            pairs = generate_training_data_from_docs(db, num_pairs=args.num_pairs)
            path = prepare_training_data(pairs, output_path=args.output)
            print(f"Generated {len(pairs)} training pairs → {path}")
        finally:
            db.close()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
