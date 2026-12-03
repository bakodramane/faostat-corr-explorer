# Deploying and sharing the dashboard

This guide takes a full-catalogue build from your own machine to a dashboard that colleagues and country experts can open in a browser. Build the data once on a machine with enough memory, pack it into a single snapshot file, and let the hosted dashboard download that snapshot when it starts.

The hosted dashboard never needs FAOSTAT credentials. It only reads the cache and the correlation store, so the Developer Portal username and password stay on the machine that runs the builds.

## Contents

1. [Before you start](#1-before-you-start)
2. [Build and check the data locally](#2-build-and-check-the-data-locally)
3. [Pack a snapshot](#3-pack-a-snapshot)
4. [Publish the snapshot](#4-publish-the-snapshot)
5. [Choose a host](#5-choose-a-host)
6. [Update the data](#6-update-the-data)
7. [Share with colleagues and country experts](#7-share-with-colleagues-and-country-experts)
8. [Troubleshooting](#8-troubleshooting)

## 1. Before you start

- **Check your organisation's policy.** Ask whether a tool built on FAOSTAT data may be hosted outside the corporate network, and on which platforms. Check the [FAOSTAT terms of use](https://www.fao.org/contact-us/terms/db-terms-of-use/en/) for redistribution and attribution.
- **Decide who may see it.** The dashboard has no sign-in of its own. Access control comes from the host: a firewall or single sign-on on an internal server, a private Hugging Face Space, or a viewer list on Streamlit Community Cloud.
- **Know the memory profile.** The Explorer (Home) and Heatmap pages load and transform the selected domains in memory: one small domain needs little, but the full catalogue needs several GB (about 3 GB of matrices for 49 domains, more during transformation). The Leaderboard also reads the raw cache of every domain in the chosen configuration to label its variables: with the 60-domain store, its first load peaked at about 5 GB on a test run (later loads are cached). For the full catalogue, plan for a host with at least 8 GB, and 16 GB or more for heavy Explorer use.

## 2. Build and check the data locally

1. Set the data directory in `.env` to a local folder outside OneDrive or any other synced folder:

   ```
   FAOSTAT_CORR_DATA_DIR=C:\faostat-corr-data
   ```

   Confirm which folder will be used:

   ```powershell
   .venv\Scripts\python.exe -c "from faostat_corr.storage.cache import DATA_DIR; print(DATA_DIR.resolve())"
   ```

2. Build the cache and correlation store with the recipe in the README, [Build the full FAOSTAT cache and store](../README.md#build-the-full-faostat-cache-and-store). Allow about two hours on a 32 GB laptop. Every `correlate` configuration you run (transform, method, year range) is stored and shipped in the snapshot, so build the ones your users need.

3. Open the dashboard and check all three pages before you share anything:

   ```powershell
   .venv\Scripts\streamlit.exe run src/faostat_corr/app/Home.py
   ```

## 3. Pack a snapshot

Stop the dashboard and any `correlate` run first, so the DuckDB store is closed. Then pack everything into one zip file:

```powershell
.venv\Scripts\python.exe -m faostat_corr.cli pack-snapshot --out C:\temp\faostat-data-2026-11-30.zip
```

The command writes the zip and a `.sha256` file beside it, and prints the SHA-256 checksum. The zip holds `manifest.json`, `correlations.duckdb`, `raw/*.parquet` and `registry/*.parquet`, and nothing else: no credentials and no `.env`. A 60-domain snapshot is about 0.5 GB.

Name each snapshot after the date of the data pull, so users can tell which data they are looking at.

## 4. Publish the snapshot

The snapshot needs a stable https URL that the host can download. The data is not committed to Git: it is gitignored, and the largest parquet file (TCL) is over GitHub's 100 MB file limit.

**GitHub Release (public repository).** Release assets can be up to 2 GB each:

```powershell
gh release create data-2026-11-30 C:\temp\faostat-data-2026-11-30.zip C:\temp\faostat-data-2026-11-30.zip.sha256 --title "Data snapshot 2026-11-30" --notes "FAOSTAT cache and correlation store, 60 domains."
```

The download URL is then:

```
https://github.com/<owner>/<repo>/releases/download/data-2026-11-30/faostat-data-2026-11-30.zip
```

A release on a public repository is public. Only use this route if you are allowed to publish the derived data.

**Hugging Face dataset (public or private).** Create a dataset repository, upload the zip, and use its `resolve` URL, for example `https://huggingface.co/datasets/<org>/<dataset>/resolve/main/faostat-data-2026-11-30.zip`. For a private dataset, create a read-only access token and give it to the host as `FAOSTAT_CORR_DATA_TOKEN` (a secret, never a plain variable or a file in the repository).

**Internal file share.** For an internal server, copy the zip to the server and pass its local path instead of a URL (see option A).

The hosted dashboard reads three settings:

| Setting | Meaning |
|---|---|
| `FAOSTAT_CORR_DATA_URL` | The snapshot's https URL (or a local path for `fetch-snapshot`). |
| `FAOSTAT_CORR_DATA_SHA256` | Its checksum. Recommended: a mismatch stops the download from being used. |
| `FAOSTAT_CORR_DATA_TOKEN` | A bearer token, only for a private download location. Store it as a secret. |

When the data directory is empty, the first page view downloads, checks and unpacks the snapshot, then the dashboard starts normally. The download can take several minutes on a slow connection (about 7 minutes for the 382 MB snapshot on a 1 MB/s link). Certificates are checked against the operating system's trust store, so it also works on networks that inspect HTTPS, as long as the organisation's root certificate is installed. When the data directory already holds a cache, nothing is downloaded.

## 5. Choose a host

| Option | Best for | Memory | Access control |
|---|---|---|---|
| **A. Internal server or VM** | Colleagues on the organisation's network | As much as the machine has (16–32 GB for full use) | Firewall, reverse proxy, single sign-on |
| **B. Hugging Face Docker Space** | External country experts, free hosting | About 16 GB on the free CPU tier at the time of writing | Private Space inside a Hugging Face organisation |
| **C. Streamlit Community Cloud** | A quick demo with a few domains | About 1–3 GB at the time of writing | Viewer list by email |

Platform limits change. Check the current limits on the provider's own pages before you choose.

### A. Internal server or VM

1. Install Python 3.11 or 3.12 and clone the repository on the server.
2. Create the environment and install the package:

   ```powershell
   py -m venv .venv
   .venv\Scripts\pip.exe install .
   ```

3. Put `FAOSTAT_CORR_DATA_DIR=D:\faostat-corr-data` (or similar) in `.env`, then either run the full build on the server (add FAOSTAT credentials to `.env`) or unpack a snapshot:

   ```powershell
   .venv\Scripts\python.exe -m faostat_corr.cli fetch-snapshot --url \\fileshare\faostat\faostat-data-2026-11-30.zip --sha256 <checksum>
   ```

4. Start the dashboard on the network interface:

   ```powershell
   .venv\Scripts\streamlit.exe run src\faostat_corr\app\Home.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
   ```

5. Ask IT to put it behind a reverse proxy (IIS or nginx) with sign-in, and to run it as a service so it restarts with the machine.

Alternatively, build and run the container from the repository's `Dockerfile` on any Docker host:

```powershell
docker build -t faostat-corr --build-arg FAOSTAT_CORR_DATA_URL=<url> --build-arg FAOSTAT_CORR_DATA_SHA256=<checksum> .
```

```powershell
docker run -d --restart unless-stopped -p 8501:8501 faostat-corr
```

### B. Hugging Face Docker Space

1. Create a Hugging Face organisation for the project and invite colleagues and country experts as members with read access.
2. In the organisation, create a new Space: SDK **Docker**, template **Blank**, visibility **Private**.
3. Clone the Space repository, copy in `deploy/huggingface/Dockerfile` and `deploy/huggingface/README.md` from this repository, then commit and push. The README's header tells Hugging Face to use port 8501.
4. In the Space's **Settings → Variables and secrets**, add `FAOSTAT_CORR_DATA_URL` and `FAOSTAT_CORR_DATA_SHA256` as variables, and `FAOSTAT_CORR_DATA_TOKEN` as a secret if the snapshot is private.
5. Open the Space. The first start downloads the snapshot, which takes a minute or two.

The Space's Dockerfile builds the app from this repository's `main` branch. Set `REPO_REF` in it to a tag or commit so the Space only changes when you choose. Free Spaces go to sleep after a period without visitors and have no persistent storage, so the snapshot is downloaded again when the Space wakes.

### C. Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns the repository.
2. Choose **Create app**, pick the repository and branch, and set the main file path to `src/faostat_corr/app/Home.py`.
3. Under **Advanced settings**, choose Python 3.12 and paste the settings into **Secrets**:

   ```toml
   FAOSTAT_CORR_DATA_URL = "https://github.com/<owner>/<repo>/releases/download/data-2026-11-30/faostat-data-2026-11-30.zip"
   FAOSTAT_CORR_DATA_SHA256 = "<checksum>"
   ```

4. Deploy. The repository's `requirements.txt` installs the package, and `.streamlit/config.toml` applies the theme.
5. In the app's sharing settings, restrict viewing to invited email addresses if the app should not be public. Check what your account allows: an app deployed from a public repository may be public by default.

The free tier has too little memory for the full catalogue: the Leaderboard alone peaked at about 5 GB with the 60-domain store. Use this option for a demo built from a few smaller domains (a separate build with its own data directory, `correlate` and `pack-snapshot`), and use option A or B for the full catalogue.

## 6. Update the data

FAOSTAT publishes domain updates on its own release calendar, so a monthly or release-driven update is usually enough.

1. On the build machine, stop the dashboard and run `refresh` and `correlate` for the full domain list (or re-run the full-build recipe).
2. Pack a new snapshot with a new date in its name, and publish it as in section 4.
3. Point the host at it:
   - **A:** run `fetch-snapshot` with `--force` and the new path, then restart the dashboard.
   - **B:** change `FAOSTAT_CORR_DATA_URL` and `FAOSTAT_CORR_DATA_SHA256` in the Space settings and restart the Space.
   - **C:** change the secrets and reboot the app from its menu.

`fetch-snapshot --force` overwrites files but does not delete files that the new snapshot leaves out. For a clean replacement on a server, empty the data directory first.

Keep at least the previous snapshot, so you can roll back by pointing the host at the old URL.

## 7. Share with colleagues and country experts

- Send the link together with the User Guide (`docs/FAOSTAT_Correlation_Explorer_User_Guide.docx`), and point people to each page's **How to interpret** popover.
- Say which snapshot they are looking at. The Explorer's **Cache status** panel shows when each domain was pulled.
- Explain that the dashboard is read-only: exports download to the user's own computer, and nobody can change the shared data.
- Remind users that correlations are screening results. They are not evidence of a causal or structural relationship, and a candidate predictor should be checked with the backtest and country-level views before it is used.
- Collect feedback through GitHub issues, or a shared form if your experts have no GitHub accounts.

## 8. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| "The data snapshot could not be loaded: Checksum mismatch" | The URL points to a different file than the checksum. Copy both again from the release's `.sha256` file, then reboot the app. |
| "...could not download the snapshot: ... CERTIFICATE_VERIFY_FAILED" | The downloader checks certificates against the operating system's trust store, so this usually means the machine does not trust the certificate it was shown. On a network that inspects HTTPS, ask IT to install the organisation's root certificate in the system store. Do not turn verification off. As a stopgap, download the zip with `gh release download` or a browser and pass its local path to `fetch-snapshot`. |
| "...could not download the snapshot: HTTP Error 404" | The URL is wrong, or the snapshot is private and no token is set. |
| The pages say no domains are cached | `FAOSTAT_CORR_DATA_URL` is not set, or the app was not rebooted after it was set. |
| `pack-snapshot` refuses because a `.wal` file exists | The store is open. Stop the dashboard and any `correlate` run, then pack again. |
| The app restarts or shows "Oh no" on the Leaderboard or when many domains are selected | Not enough memory on the host. Use a smaller snapshot or move to option A or B. |
| The Leaderboard is empty | The snapshot was packed before `correlate` finished. Build the store, then pack again. |
