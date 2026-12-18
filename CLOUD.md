# One private, paper-only host

## Choose a host before spending

Use one always-on VM with local persistent storage and two containers. Plan for 2 CPUs, 8–12 GB RAM and at least 40 GB disk plus your private files, growth and backups. Check available memory during V4 validation and with the dashboard open. Historical pandas frames and the real joblib bundle can dominate startup. Their peak footprint is unknown. The worker polls public feeds, retains a 30-day candle buffer and appends journal and book history. The CPU image uses the matching xgboost-cpu release, limits numerical thread counts and runs synthetic V4 and concurrency tests during build. An isolated Linux startup without the private bundle used about 114 MiB worker RSS and 67 MiB dashboard RSS before opening the UI. These figures exclude model validation, inference, browser sessions, Docker and OS memory. There is no automatic deletion of research. Rotate and back up logs and check disk growth weekly.

* [Oracle Always Free](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm) is the first choice for a zero-dollar trial. Choose an eligible home-region Ampere A1 Linux instance within 1,500 OCPU-hours and 9,000 GB-hours per month (2 OCPUs and up to 12 GB). Confirm storage, network and all other line items are free before provisioning. Capacity varies and idle machines can be reclaimed. ARM64 needs a native build and private model parity test. The small free AMD VM has little memory headroom.
* [Railway](https://docs.railway.com/pricing/plans) Hobby starts at $5 including usage. At standard rates a service averaging 2 GB RAM, 0.25 vCPU and 10 GB storage would be roughly $26.50/month plus egress. Sleeping services interrupt stops. Separate services cannot share this local SQLite volume as configured. Avoid this topology there.
* [Hetzner Cloud](https://www.hetzner.com/cloud/) or a similar x86 Linux VPS is the alternative for predictable capacity. Budget roughly $10–20/month depending on location, taxes, backups and IPv4. Check the quote before authorizing anything. No paid deployment is required to test locally.

## First deployment

1. On a VM you control install Docker Engine and Compose v2 using the [Ubuntu instructions](https://docs.docker.com/engine/install/ubuntu/). Use rootful Docker for the UID mapping below. Allow SSH only from your trusted addresses or VPN. Keep port 8501 closed externally. Use SSH keys and disable password login after verifying your keys. Use a dedicated unprivileged login. Check exchange access rules for your region.
2. For private GitHub access generate a read-only deploy key on the VM. Add only its public half under repository Settings → Deploy keys. Keep write access off. Verify GitHub's SSH host fingerprint. Never put tokens in a clone URL. This guide does not change repository visibility.

```bash
ssh-keygen -t ed25519 -f ~/.ssh/kalshi_deploy
cat ~/.ssh/kalshi_deploy.pub
# After registering the public key
export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/kalshi_deploy -o IdentitiesOnly=yes"
git clone --single-branch --branch team/paper-command-center git@github.com:LydiaJP/ETH-Kalshi-Bot.git paper
cd paper
git log -1 --oneline
mkdir -p data/team models logs
chmod 700 data models logs
sudo systemctl enable --now docker
sudo docker compose config -q
sudo docker compose build worker
```

3. Move one authoritative account. Block new entries with the dashboard emergency stop, let any open positions close or settle, then Ctrl+C both Windows processes. Stops cannot run when offline. Keep a complete backup. **Only on a fresh destination**, copy a consistent SQLite backup and the four trusted private files over SSH. Never upload keys, .env or an account snapshot. Do not run the Windows worker after handover. Use this PowerShell from the Windows project root.

```powershell
$vm = Read-Host 'VM login such as ubuntu@host'
$backup = Join-Path $env:TEMP ("team-" + [guid]::NewGuid() + ".db")
.\.venv\Scripts\python.exe -c "import sqlite3,sys; a=sqlite3.connect('file:data/team/team.db?mode=ro',uri=True); b=sqlite3.connect(sys.argv[1]); a.backup(b); assert b.execute('pragma integrity_check').fetchone()[0]=='ok'; b.close(); a.close()" $backup
if ($LASTEXITCODE) { throw 'Backup failed' }
scp $backup "${vm}:paper/data/team/team.db"
if ($LASTEXITCODE) { throw 'Ledger copy failed' }
scp models/best_model_v4.joblib "${vm}:paper/models/"
scp data/feature_columns_v4.csv data/training_dataset_v4.pkl data/holdout_predictions_v4.csv "${vm}:paper/data/"
```

4. On the VM verify all files before startup. Keep model input trusted because Python pickle can execute code. Only the data and logs directories are writable. The cloud service does not require Kalshi credentials. The separate optional read-only balance sync is not launched. BTC still needs an independently validated producer on the host. A copied old prediction cannot stay current.

```bash
cd ~/paper
ls -lh data/team/team.db models/best_model_v4.joblib data/{feature_columns_v4.csv,training_dataset_v4.pkl,holdout_predictions_v4.csv}
sudo chown -R 10001:10001 data models logs
sudo chmod -R go-rwx data models logs
sudo docker compose run --rm --no-deps --entrypoint python worker -m src.team --diagnose-eth
# Verify parity, contract alignment and inputs before continuing
sudo docker compose up -d --no-build
sudo docker compose ps
sudo docker compose logs --tail 40 worker
sudo docker compose exec worker python -m src.paper_check
sudo docker stats --no-stream
```

5. From Windows open an SSH tunnel and visit http://127.0.0.1:8501. On a phone use an SSH client with local port forwarding to the VM loopback address or a private VPN with an authenticated tunnel. Never expose the dashboard publicly. It can change paper settings. Closing the tunnel leaves the services running.

```powershell
ssh -N -L 8501:127.0.0.1:8501 $vm
```

Confirm portfolio identity and settings before using Resume paper. Check the diagnostic again during the third consecutive ETH window. The Docker health checks cover HTTP and recent worker/stop activity. Read the actual prediction and feed messages separately. A fresh heartbeat can coexist with failed APIs. Process exits restart automatically unless manually stopped. Docker does not restart a hung but running service solely because it is unhealthy. Check logs and restart the affected service if needed. Journal and position state survive service restarts. Never scale out a SQLite worker.

## Maintenance

Halt entries, allow settlement, stop both services and back up data, models and logs securely before updates. Keep old backups off-host. Run the following from ~/paper. Keep an existing populated ledger in place.

```bash
sudo docker compose stop
export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/kalshi_deploy -o IdentitiesOnly=yes"
git pull --ff-only origin team/paper-command-center
sudo docker compose build worker
sudo docker compose up -d --no-build
sudo docker compose ps
df -h .
sudo du -sh data logs models
```
