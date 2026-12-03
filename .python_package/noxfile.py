# GridTools
#
# Copyright (c) 2014-2021, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import shutil

import nox


_ROOT = ".."


nox.options.sessions = ["test_src", "test_wheel"]


@nox.session
def test_src(session: nox.Session):
    session.install(_ROOT)
    session.install("pytest")
    session.run("pytest", "tests", *session.posargs)


@nox.session
def build_wheel(session: nox.Session):
    dist_path = session.cache_dir.joinpath("dist").absolute()
    session.install("build")
    session.run("python", "-m", "build", "--wheel", "-o", str(dist_path), _ROOT)
    session.log(f"built wheel in {dist_path}")


@nox.session
def test_wheel(session: nox.Session):
    session.notify("build_wheel")
    for python in ("3.11", "3.12", "3.13", "3.14", "3.15"):
        session.notify(f"test_wheel_with_python-{python}")


@nox.session(python=["3.11", "3.12", "3.13", "3.14", "3.15"])
def test_wheel_with_python(session: nox.Session):
    wheel_path = next(session.cache_dir.joinpath("dist").glob("gridtools_cpp-*.whl"))
    session.install("pytest")
    session.install(str(wheel_path))
    session.run("pytest", "tests", *session.posargs)


@nox.session
def clean(session: nox.Session):
    shutil.rmtree(session.cache_dir.joinpath("dist"), True)
