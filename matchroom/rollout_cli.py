"""Entry point run inside each Modal Sandbox: decode a job, run it, print JSON."""

import base64
import json
import sys

from matchroom.whatif import run_job


def main():
    job = json.loads(base64.b64decode(sys.argv[1]))
    print(json.dumps(run_job(job)))


if __name__ == "__main__":
    main()
