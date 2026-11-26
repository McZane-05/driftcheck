"""`python -m driftcheck` or `driftcheck` starts the GUI."""


def main() -> None:
    from driftcheck.gui.app import launch

    launch()


if __name__ == "__main__":
    main()
