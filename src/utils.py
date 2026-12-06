def colabsetup():
    import os
    from pathlib import Path
    import subprocess
    import sys
    repo = Path("/content/EE_MIMO_PROJECT")
    if (repo / ".git").exists():
        subprocess.run(["git", "pull", "--ff-only", "origin", "main"], cwd=repo, check=True)
    else:
        subprocess.run([
            "git", "clone", "--depth", "1", "--branch", "main",
            "https://github.com/billlllllllly/EE_MIMO_PROJECT.git", str(repo),
        ], check=True)

    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    from google.colab import drive #type:ignore
    drive.mount("/content/drive")

def folder_naming(rx:int, tx:int, modulation:str) -> str:
    filename = f"{rx}_by_{tx}_{modulation}"
    return filename

def pmapnet_naming(rx: int, tx: int, modulation: str, hidden_multipliers: list[int]) -> str:
    factors = "-".join(map(str, hidden_multipliers))
    return f"PMAPNET_{rx}_by_{tx}_{modulation}_hm{factors}"
