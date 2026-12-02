SYNTHETIC TEST DATA - NOT MEASUREMENTS

logs/       hand-written trtexec / tegrastats style log snippets with made-up numbers, used only to test
            scripts/parse_results.py (run: python3 fixtures/run_tests.py)
fake_bin/   a fake trtexec and a fake tegrastats used to run scripts/run_all.sh end to end on a machine
            without TensorRT (TRTEXEC=fixtures/fake_bin/trtexec TEGRASTATS=fixtures/fake_bin/tegrastats).
            Everything they print is fake. FAKE_TS_NOROOT=1 makes the fake tegrastats omit the clock and NVDLA
            fields (to test the warning); set TEGRASTATS_SUDO=0 when testing on a machine where sudo works.
