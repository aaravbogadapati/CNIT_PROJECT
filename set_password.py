#!/usr/bin/env python3
"""
Set the web viewer password.

Usage:
    python3 set_password.py
"""

import getpass
import bcrypt
import config


def main():
    print("Set a password for the security camera web viewer.\n")
    pw = getpass.getpass("New password: ")
    confirm = getpass.getpass("Confirm:      ")

    if pw != confirm:
        print("Passwords do not match.")
        return

    if len(pw) < 6:
        print("Password must be at least 6 characters.")
        return

    hashed = bcrypt.hashpw(pw.encode(), bcrypt.gensalt())
    with open(config.PASSWORD_FILE, "wb") as f:
        f.write(hashed)

    print(f"Password saved to {config.PASSWORD_FILE}")


if __name__ == "__main__":
    main()
