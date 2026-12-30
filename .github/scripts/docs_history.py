"""Retain the five original guide commits independently of old branches."""

import subprocess

# The first nine extension tags omit the guide. The last tag in each group
# names its archival Git ref. Never repoint one to correct an article.
ARCHIVES = {
    "306065b29e966d1a0850c5a946936c6616f87a2c": ("v0.1.0",),
    "60204ed00b8e268bf2b606be4515aad3827daeac": ("v0.2.0", "v0.3.0"),
    "daa5e443383f40688e6dc418409b7a3ad40155e8": ("v0.3.1", "v0.3.2", "v0.4.0"),
    "cea0d74f9ed84f731591277c4f600b83291952ef": ("v0.5.0", "v0.6.0"),
    "036b14defa304687e89519dc6fa6ea01207cb77f": ("v0.7.0",),
}
LEGACY = {tag: commit for commit, tags in ARCHIVES.items() for tag in tags}


def archive_refs():
    return [f"{commit}:refs/tags/docs-{tags[-1]}" for commit, tags in ARCHIVES.items()]


if __name__ == "__main__":
    # No force. If any existing tag disagrees, leave the entire set untouched.
    subprocess.run(["git", "push", "--atomic", "origin", *archive_refs()], check=True)
