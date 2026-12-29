"""MCP client entry point; works with an absolute path from any directory."""
import os

if __name__ == "__main__":
    # Child processes such as the audio decoder do not need the host's tokens.
    allowed = {"PATH","SYSTEMROOT","WINDIR","COMSPEC","SYSTEMDRIVE","TEMP","TMP",
               "TMPDIR","USERPROFILE","HOME","APPDATA","LOCALAPPDATA","LANG","LC_ALL",
               "VIRTUAL_ENV","NUMBER_OF_PROCESSORS","PROCESSOR_ARCHITECTURE",
               "NUMBA_CACHE_DIR","XDG_CACHE_HOME","PYTHONUTF8","PYTHONIOENCODING"}
    for field in tuple(os.environ):
        if field.upper() not in allowed:
            del os.environ[field]
    from studio.mcp_server import main

    main()
