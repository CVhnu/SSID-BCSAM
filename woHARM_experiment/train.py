#!/usr/bin/env python3
"""Entry point: train w/o HARM experiment. See README.md."""
import sys
from workflow import main

if __name__ == "__main__":
    sys.argv.insert(1, "train")
    main()
