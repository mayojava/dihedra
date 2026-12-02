import argparse
import os


def main():
    parser = argparse.ArgumentParser(
        description="Run the local Dihedra model observatory."
    )
    parser.add_argument("--port", type=int, default=7777)
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    if args.data_dir:
        os.environ["DIHEDRA_DATA_DIR"] = os.path.abspath(args.data_dir)
    import uvicorn

    uvicorn.run(
        "dihedra.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
