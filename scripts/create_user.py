"""Create or verify a LifeOps account from the server console.

Useful for container, systemd, and reverse-proxy deployments where the browser
request does not arrive from 127.0.0.1. Run from the repository root:

    python -m scripts.create_user <username>
    printf '%s\n' '<password>' | python -m scripts.create_user <username> --password-stdin

The command talks to the same SQLite database as the server; run it with the
service's environment and, when the service is running, the same database file.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from app.src.common.config.db_config import init_db
from app.src.service.auth_service import login_user, logout


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    if not sys.stdin.isatty():
        raise ValueError("没有交互终端；请使用 --password-stdin 从标准输入传入密码")
    password = getpass.getpass("密码（至少 8 位）：")
    confirmation = getpass.getpass("再次输入密码：")
    if password != confirmation:
        raise ValueError("两次输入的密码不一致")
    return password


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="创建或验证 LifeOps 本地账户")
    parser.add_argument("username", help="登录用户名（1-50 个字符）")
    parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="从标准输入读取密码（适合脚本和容器）",
    )
    args = parser.parse_args(argv)

    username = args.username.strip()
    if not 1 <= len(username) <= 50:
        print("用户名长度必须在 1 到 50 之间。", file=sys.stderr)
        return 2
    try:
        password = _read_password(args.password_stdin)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not 8 <= len(password) <= 128:
        print("密码长度必须在 8 到 128 之间。", file=sys.stderr)
        return 2

    init_db()
    try:
        token = login_user(username, password, allow_create=True)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    # The CLI only needs the account; do not leave an unused browser session.
    logout(token)
    print(f"账户已就绪：{username}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
