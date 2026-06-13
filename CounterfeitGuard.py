import sys
import os
from pathlib import Path


def main():
    if getattr(sys, "frozen", False):
        base_dir = Path(sys._MEIPASS)
    else:
        base_dir = Path(__file__).resolve().parent

    os.chdir(str(base_dir))
    sys.path.insert(0, str(base_dir))

    host = "127.0.0.1"
    port = 8899

    print(f"Counterfeit Guard v1.0  |  {host}:{port}")
    print("Server starting, please wait...")

    import uvicorn
    uvicorn.run(
        "serving.app:app",
        host=host,
        port=port,
        log_level="warning",
        server_header=False,
    )


if __name__ == "__main__":
    main()
