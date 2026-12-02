"""Build IPOL 2014/104 locally; only instrument output, preserve detection code.

Third-party files remain outside version control. Supply official Eigen 3.2.1
and libpng development files. Does not execute training or upstream shell scripts.
"""

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from cv_object_detection.datasets.mit_cmu import sha256

FILES = (
    "TrainExamples.h",
    "boostUtil.h",
    "detect.cpp",
    "detectUtil.cpp",
    "detectUtil.h",
    "commonUtil.cpp",
    "commonUtil.h",
    "Detector.cpp",
    "Detector.h",
    "io_png.c",
    "io_png.h",
    "connected.h",
    "README.md",
)
ANCHOR = "\tnSquares = areas.size();\n\tfor(int k = 0; k < nSquares; k++){"
EXPORT = """\tnSquares = areas.size();
    for (int idx = 0; idx < nSquares; ++idx)
        std::cout << "IPOL_BOX " << ppMode << " " << areas[idx].pos_j << " "
                  << areas[idx].pos_i << " " << areas[idx].side << std::endl;
\tfor(int k = 0; k < nSquares; k++){"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--eigen-archive", type=Path, required=True)
    parser.add_argument("--png-include", type=Path, required=True)
    parser.add_argument("--png-library", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--output", type=Path, default=Path("data/processed/ipol_build"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a fresh build directory")
    output = args.output.resolve()
    output.mkdir(parents=True)
    source, eigen = output / "source", output / "eigen"
    source.mkdir()
    with tarfile.open(args.source_archive) as archive:
        for filename in FILES:
            stream = archive.extractfile(f"vj_20140328/{filename}")
            if stream is None:
                raise ValueError(f"Missing IPOL source: {filename}")
            with stream:
                (source / filename).write_bytes(stream.read())
    util = source / "detectUtil.cpp"
    text = util.read_text(encoding="utf-8")
    if text.count(ANCHOR) != 1:
        raise ValueError("Unexpected IPOL source version; refusing instrumentation")
    util.write_text(text.replace(ANCHOR, EXPORT), encoding="utf-8")
    with tarfile.open(args.eigen_archive) as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if member.isfile() and len(parts) == 2 and parts[1].startswith("COPYING"):
                stream = archive.extractfile(member)
                if stream is not None:
                    with stream:
                        (output / parts[1]).write_bytes(stream.read())
            if (
                member.isfile()
                and len(parts) > 2
                and parts[1] == "Eigen"
                and not any(p in {"..", "/"} for p in parts)
            ):
                destination = eigen.joinpath(*parts[1:])
                destination.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError("Missing Eigen archive member")
                with stream:
                    destination.write_bytes(stream.read())
    cxx = shutil.which(args.cxx)
    cc = shutil.which(args.cc)
    if cxx is None or cc is None:
        raise FileNotFoundError("Install/provide C and C++ compilers")
    objects = []
    commands = []
    with (output / "build.log").open("w", encoding="utf-8") as log:
        for filename in (
            "io_png.c",
            "detect.cpp",
            "detectUtil.cpp",
            "commonUtil.cpp",
            "Detector.cpp",
        ):
            obj = output / (filename + ".o")
            command = [
                cc if filename.endswith(".c") else cxx,
                "-O2",
                "-DNDEBUG",
                "-Ieigen",
                "-I" + str(args.png_include.resolve()),
                "-c",
                "source/" + filename,
                "-o",
                obj.name,
            ]
            if filename.endswith(".cpp"):
                command.insert(1, "-std=c++11")
            else:
                # Upstream io_png.c omits string.h, rejected by modern GCC.
                command[1:1] = ["-include", "string.h"]
            commands.append(command)
            subprocess.run(command, cwd=output, check=True, stdout=log, stderr=log, timeout=180)
            objects.append(obj.name)
        binary = output / "detect.exe"
        command = [cxx, *objects, str(args.png_library.resolve()), "-o", binary.name]
        commands.append(command)
        subprocess.run(command, cwd=output, check=True, stdout=log, stderr=log, timeout=180)
    metadata = {
        "source_url": "https://www.ipol.im/pub/art/2014/104/vj_20140328.tar.gz",
        "source_sha256": sha256(args.source_archive),
        "eigen_sha256": sha256(args.eigen_archive),
        "eigen_version": "3.2.1",
        "png_library_sha256": sha256(args.png_library),
        "binary_sha256": sha256(binary),
        "embedded_model_sha256": sha256(source / "Detector.cpp"),
        "compiler": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
        "commands": commands,
        "openmp": False,
        "instrumentation": "Export mode,x,y,side after postprocessing; detection unchanged",
        "license": "GPL-3.0-or-later; io_png and dependencies retain their own notices",
        "runtime_dir": str(args.runtime_dir.resolve()) if args.runtime_dir else None,
    }
    (output / "build.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(binary)


if __name__ == "__main__":
    main()
