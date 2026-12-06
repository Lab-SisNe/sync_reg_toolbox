# Python environment

The project environment is the micromamba prefix `.micromamba/` at the
repository root (built from environment.yml; Python 3.14, Brian 2). Run
everything with its interpreter, from the repository root:

    .micromamba/bin/python figures/fig_<name>.py

or `~/.local/bin/micromamba run -p ./.micromamba python ...`. There is no
`python` on the PATH, and the system `python3` lacks the dependencies.
