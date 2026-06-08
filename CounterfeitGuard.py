import sys
import os
import webbrowser
import threading
import time
from pathlib import Path

def main():
    # Determine base directory (works in PyInstaller bundle and dev mode)
    if getattr(sys, 'frozen', False):
        base_dir = Path(sys._MEIPASS)
    else:
        base_dir = Path(__file__).resolve().parent
    
    os.chdir(str(base_dir))
    sys.path.insert(0, str(base_dir))
    
    host = "127.0.0.1"
    port = 8899
    url = f"http://{host}:{port}"
    
    print("=" * 50)
    print("  Counterfeit Guard v1.0.0")
    print("  Deepfake Detection Desktop App")
    print("=" * 50)
    print(f"\nStarting server on {url} ...")
    
    import uvicorn
    
    # Open browser after a short delay
    def open_browser():
        time.sleep(3)
        print(f"\nOpening {url} in your browser...")
        webbrowser.open(url)
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    uvicorn.run(
        "serving.app:app",
        host=host,
        port=port,
        log_level="warning",
        server_header=False,
    )

if __name__ == "__main__":
    main()
