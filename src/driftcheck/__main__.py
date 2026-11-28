"""Opens the window. Used by the `driftcheck` command and by `python -m driftcheck`."""


def main():                                                   # the driftcheck command runs this function
	import driftcheck.window                                  # importing window.py builds the window and opens it


if __name__ == "__main__":                                    # also works with: python -m driftcheck
	main()
