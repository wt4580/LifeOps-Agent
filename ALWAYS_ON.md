# 常驻运行与主动提醒

LifeOps-Agent 的 Web 服务和提醒调度器运行在同一个 Python 进程里。常驻部署后，它不依赖浏览器保持打开：APScheduler 会持续扫描业务数据库，在提醒到点时写入应用内通知，并按配置尝试 Server酱/Pushover 推送；进程重启或主机休眠后，窗口内的遗漏提醒会自动补发一次。

## 能力与边界

- **主动提醒**：支持单次、每天、每周；可设置提前 `N` 分钟；到点写入 `proactive_notifications`，按 `reminder:<id>:<occurrence>` 幂等去重。
- **应用内通知**：Web 顶部铃铛显示未读数，侧边栏可查看近期通知并全部已读；浏览器桌面通知需要在通知面板中手动授权，且只在页面打开时有效。
- **外部推送**：配置 `SERVERCHAN_KEY` 或 `PUSHOVER_USER_KEY` + `PUSHOVER_API_TOKEN` 后发送；外部推送是尽力而为（best effort），失败不会丢失已经持久化的应用内通知。推送渠道是实例级配置，不是按用户隔离的；多用户部署时建议每个用户独立实例。
- **停机补发**：默认补发 `REMINDER_CATCH_UP_MINUTES=360` 分钟内的提醒；超过窗口的提醒不会无限重发。
- **常驻形态**：单进程、单副本、SQLite 持久化。不要把 Uvicorn worker 数调成多个，也不要同时启动多个调度进程，否则同一提醒可能被重复处理。
- **不是 HA**：当前实现没有多节点选主、分布式锁或跨进程调度；主机长期离线期间不会产生提醒。

## 必填配置

复制配置模板并填写模型密钥：

```bash
cp app/src/common/env/.env.example app/src/common/env/.env
```

常驻运行至少确认：

| 变量 | 建议值 | 说明 |
| --- | --- | --- |
| `QWEN_API_KEY` | 实际密钥 | 真实模型模式必填 |
| `DEMO_MODE` | `false` | 常驻真实使用不要用演示模式 |
| `DEMO_SEED` | `false` | 演示种子只能在演示模式 | 
| `SCHEDULER_ENABLED` | `true` | 关闭后不会扫描提醒、晨报和复盘 |
| `SCHEDULER_TIMEZONE` | `Asia/Shanghai` | 留空则使用主机本地时区 |
| `TZ` | `Asia/Shanghai` | 容器/systemd 运行环境时区 |
| `REMINDER_POLL_SECONDS` | `60` | 提醒扫描间隔（10–3600 秒） |
| `REMINDER_CATCH_UP_MINUTES` | `360` | 停机后补发窗口（0–10080 分钟） |
| `REMINDER_MAX_PUSHES_PER_TICK` | `5` | 单次扫描最多处理的提醒数 |
| `SERVERCHAN_KEY` | 可选 | 微信推送 |
| `PUSHOVER_USER_KEY` / `PUSHOVER_API_TOKEN` | 可选 | Pushover 推送 |

提醒时间和 `due_at` 按服务端本地时间保存；请保持操作系统时区、`TZ` 和 `SCHEDULER_TIMEZONE` 一致，否则定时任务的触发时间与展示时间可能错位。

## Windows：登录后常驻

项目提供计划任务脚本，适合个人电脑。它会以当前用户身份在登录时启动 Web 服务和调度器，并在进程退出后自动重启。建议使用 Python 3.11 或 3.12（项目固定依赖在更新版本上可能没有可用 wheel）。

```powershell
cd C:\Users\35561\Desktop\2
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
Copy-Item app\src\common\env\.env.example app\src\common\env\.env
# 编辑 .env，至少填写 QWEN_API_KEY

powershell -NoProfile -ExecutionPolicy Bypass -File deploy\windows\install-always-on.ps1 -StartNow
```

- 注册前脚本会检查 `.env`；缺少文件、缺少可用 `QWEN_API_KEY` 且未设置 `DEMO_MODE=true` 时会直接报错，避免注册一个无法启动的任务。
- 需要 PowerShell 计划任务模块；如提示权限不足，请用管理员 PowerShell 运行注册命令。
- 该任务在**用户登录后**启动，不是开机未登录时的 Windows 服务。
- 本机浏览器首次注册需要通过 `http://127.0.0.1:5000` 访问；若通过远程地址访问，请先在项目目录执行：
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.create_user YOUR_USERNAME
  ```
- 运行日志：`data\logs\lifeops.out.log`、`data\logs\lifeops.err.log`。
- 卸载：`powershell -NoProfile -ExecutionPolicy Bypass -File deploy\windows\install-always-on.ps1 -Uninstall`。
- 也可以直接手动运行 `deploy\windows\always-on.ps1` 做前台守护。

验证：

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health/scheduler | ConvertTo-Json -Depth 5
```

## Docker：后台常驻

```bash
cd /path/to/LifeOps-Agent
cp app/src/common/env/.env.example app/src/common/env/.env
# 编辑 .env，至少填写 QWEN_API_KEY

docker compose -f compose.always-on.yaml up -d --build
docker compose -f compose.always-on.yaml logs -f lifeops

# 容器内的请求通常经 Docker 网关转发，浏览器首次注册的 localhost 检查可能不通过。
# 在宿主机控制台初始化账户后再从浏览器登录：
docker compose -f compose.always-on.yaml exec lifeops \
  python -m scripts.create_user YOUR_USERNAME
```

- 数据落在 Docker volume `lifeops-data` 的 `/data`，容器重建不丢提醒、待办、记忆和知识库。
- 端口默认只绑定 `127.0.0.1:5000`；远程访问请放在反向代理后面。
- 文档目录通过 `LIFEOPS_DOCS_DIR` 挂载到 `/data/docs`，默认是仓库 `examples/knowledge`。
- 该配置只有一个 `lifeops` 服务实例，不要改成副本数大于 1。
- 停止：`docker compose -f compose.always-on.yaml down`。

验证：

```bash
curl http://127.0.0.1:5000/health/scheduler
```

## Linux：systemd 常驻

以下路径以 `/opt/lifeops` 为例，按实际部署位置调整。

```bash
sudo useradd --system --home /opt/lifeops --shell /usr/sbin/nologin lifeops
sudo mkdir -p /opt/lifeops
sudo chown -R lifeops:lifeops /opt/lifeops
# 把项目放到 /opt/lifeops 后：
cd /opt/lifeops
sudo -u lifeops python3.11 -m venv .venv
sudo -u lifeops .venv/bin/pip install -r requirements-core.txt
sudo -u lifeops cp app/src/common/env/.env.example app/src/common/env/.env
# 编辑 /opt/lifeops/app/src/common/env/.env

sudo cp deploy/systemd/lifeops.service /etc/systemd/system/lifeops.service
sudo systemctl daemon-reload
sudo systemctl enable --now lifeops
sudo systemctl status lifeops

# 通过反向代理或非本机浏览器访问时，先在服务器控制台初始化账户：
sudo -u lifeops /opt/lifeops/.venv/bin/python -m scripts.create_user YOUR_USERNAME
```

若路径、运行用户或数据目录不同，请同步修改 `deploy/systemd/lifeops.service` 中的 `User`、`Group`、`WorkingDirectory`、`EnvironmentFile` 和 `ExecStart`，并确保服务账号对数据库目录有写权限。

验证：

```bash
curl http://127.0.0.1:5000/health/scheduler
```

## 使用主动提醒

- **自然语言**：`每天 8 点提醒我吃药`、`明天下午 3 点提前 15 分钟提醒我交报告`、`我的提醒`、`取消提醒 3`。
- **侧边栏**：填写提醒内容、时间和重复方式后点击“添加提醒”；列表中的“取消”会停止后续触发。
- **API**：

```bash
# 登录后，用登录响应的 session_id（即用户名）访问。
curl -c cookies.txt -H "Content-Type: application/json" \
  -d '{"username":"YOUR_USERNAME","password":"YOUR_PASSWORD"}' \
  http://127.0.0.1:5000/api/auth/login

curl -b cookies.txt -H "Content-Type: application/json" \
  -d '{"session_id":"YOUR_USERNAME","title":"吃药","due_at":"2026-12-26T08:00:00","repeat_rule":"daily"}' \
  http://127.0.0.1:5000/api/reminders

curl -b cookies.txt "http://127.0.0.1:5000/api/reminders?session_id=YOUR_USERNAME"
curl -b cookies.txt "http://127.0.0.1:5000/api/notifications?session_id=YOUR_USERNAME"
```

提醒到点后，服务端会先持久化应用内通知；如果配置了外部推送渠道，再尝试发送。若希望手机在浏览器关闭时仍收到提醒，需要配置 Server酱或 Pushover，并保持服务进程常驻。

## 排查

```bash
curl http://127.0.0.1:5000/health
curl http://127.0.0.1:5000/health/scheduler
```

`/health/scheduler` 返回调度器是否运行、各任务下次触发时间、最近一次提醒扫描时间和错误类型；不包含通知正文。若 `running=false`，检查 `SCHEDULER_ENABLED`、启动日志以及是否误用了多 worker。若应用本身不可达，先看 `data/logs/lifeops.err.log` 或 `journalctl -u lifeops -f`。
