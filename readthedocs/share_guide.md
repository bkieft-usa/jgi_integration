# **Sharing a Project with a Collaborator (macOS)**

## **Introduction**

This guide covers sending a finished project to a collaborator who will use a MacBook Pro (Apple silicon or Intel). You send one zip file of the project's `project_data` folder. It holds the raw data, the configuration, the launcher (`start.command`), and the example runs in `output_data`. The collaborator installs Docker Desktop, unzips the folder, and double-clicks `start.command`. The workflow code comes with the Docker image, so they do not need this repository, Python, or Git.

The commands use the Calhoun project (`Calhoun_503256_Porphyridium`) as the example. For another project, replace that name.

- **Part 1** is for you, the sender.
- **Part 2** is for the collaborator. Send it to them with the download link.

**What the collaborator will need:**

| | |
|---|---|
| Computer | MacBook Pro with Apple silicon (M1 or later) or an Intel processor. Docker Desktop supports the current macOS and the two major versions before it. |
| Memory | 16 GB of RAM or more is recommended. |
| Disk space | At least 10 GB free: about 2 GB for Docker Desktop, 3.1 GB for the workflow image, about 0.5 GB for the unzipped project, and about 0.25 GB for each new run. |
| Permissions | An administrator account on the Mac to install Docker Desktop. If they don't have one, their IT department must install it. |
| Network | Internet access the first time, to download Docker Desktop and the workflow image. |

---

## **Part 1: Instructions for You (the Sender)**

### **Step 1: Publish the code that made the example runs**

The collaborator's computer downloads the workflow code as the published image `ghcr.io/bkieft-usa/jgi-integration`. That image must contain the code that made the runs you send. Runs made with the `:dev` image use your local checkout, including uncommitted changes, so an older published image may not be able to read their results.

1. Commit and push your changes to `main`.
2. Tag a release and push the tag (use the next unused version number):

   ```sh
   cd /Users/BKieft/Integration/jgi_integration
   git tag v1.0.0
   git push origin v1.0.0
   ```

3. On GitHub, open the repository's **Actions** tab. Wait until the image workflow for the tag shows a green check. That run publishes the images `:1.0.0` and `:1.0` for both Apple silicon (arm64) and Intel (amd64).

**Optional:** rerun the example runs with the released image (`tag=1.0.0 ./start.command`, then `jgi-integrate run --overwrite` with each run's configs). Each run's `run_manifest.json` then records the commit that made it. Runs made with the `:dev` image record no commit (`"git_sha": null`).

### **Step 2: Make a clean copy of the project folder**

Package a copy, never your working folder. The copy leaves out your developer files and Finder's hidden `.DS_Store` files.

```sh
mkdir -p ~/share_staging
cd /Users/BKieft/Integration/projects/Calhoun_503256_Porphyridium
ditto --norsrc --noextattr --noacl project_data ~/share_staging/project_data
rm -rf ~/share_staging/project_data/input_data/dev
find ~/share_staging/project_data -name .DS_Store -delete
```

Check the copy:

```sh
cd ~/share_staging/project_data
ls -l input_data/start.command input_data/docker-compose.yml   # real files (no "->"); start.command is -rwxr-xr-x
ls output_data/Calhoun_503256_Porphyridium/Dataset_Processing--*/   # the Analysis--<hash> runs you mean to send
```

- `start.command` and `docker-compose.yml` must match `docker/start.command` and `docker/docker-compose.example.yml` in the repository. If either differs, or is a symlink, copy the repository version over it: `cp`, not `ln -s`, and then `chmod +x start.command`.
- Leave only the runs you mean to send. Delete any unfinished or unwanted `Analysis--<hash>` folders.
- Keep `output_data/cache/`. It holds the KEGG, GO, and ModelSEED reference files, so the collaborator's own runs don't download them again.
- The paths in `input_data/config/project.yml` are paths inside the container (`/home/jovyan/work/...`). They work on any computer, so don't change them.

### **Step 3: Fix the image version in the shared launcher**

By default, `start.command` downloads the newest image (`:latest`) every time it starts. Set the copy you send to the release from Step 1. Your later code changes then can't change the collaborator's results or stop their copy from opening the runs:

```sh
cd ~/share_staging/project_data/input_data
sed -i '' 's/tag="${tag:-latest}"/tag="${tag:-1.0.0}"/' start.command
grep -n 'tag:-' start.command       # the second line now reads: tag="${tag:-1.0.0}"
ls -l start.command                 # still -rwxr-xr-x
```

### **Step 4: Zip the folder**

Use `ditto`. It stores the file permissions, so `start.command` stays executable. It also stores the file dates, so the explorer bundles stay current and open without being rebuilt. It adds no `__MACOSX` folder.

```sh
cd ~/share_staging
ditto -c -k --norsrc --noextattr --noqtn --noacl --keepParent project_data Calhoun_503256_Porphyridium_project_data.zip
ls -lh Calhoun_503256_Porphyridium_project_data.zip
```

The Calhoun zip is about 110 MB (about 430 MB unzipped).

### **Step 5: Test the zip yourself**

Test the zip the same way the collaborator will use it:

1. Finish your own work first. `start.command` replaces any running container named `jgi-integration` and needs ports 8888 and 8050.
2. Unzip into a new folder: `mkdir ~/share_test && ditto -x -k ~/share_staging/Calhoun_503256_Porphyridium_project_data.zip ~/share_test`.
3. Follow Part 2, Steps 6 and 7, with `~/share_test/project_data`. Check that each example run opens in the explorer within seconds. If the explorer logs "building it now", the copy is out of step with the image (see Step 1).
4. Stop the container (**Ctrl+C**), then delete `~/share_test`.

### **Step 6: Send it**

The zip is too large for email. Upload it to a file-sharing service (Box, Google Drive, or Dropbox), and send the collaborator:

- the download link,
- this guide (or just Part 2),
- the two run hashes, so they know which runs are the examples (`jgi-integrate list` also shows them),
- if they will make their own runs: `run.md`, `analysis_config_parameters_explained.md`, and `explorer.md` from `readthedocs/`.

The zip contains unpublished raw data, so share it only as your project's data agreement allows.

---

## **Part 2: Instructions for the Collaborator**

You have received a zip file named like `Calhoun_503256_Porphyridium_project_data.zip`. It contains the data, the settings, and two finished example analyses. Running it needs one program, Docker Desktop. Everything else downloads automatically.

### **Step 1: Check which processor your Mac has**

Click the **Apple menu** (top-left corner) → **About This Mac**.

- **Chip: Apple M1, M2, M3, M4 …**: you have **Apple silicon**.
- **Processor: … Intel …**: you have an **Intel** Mac.

Note the **macOS** version shown in the same window as well.

### **Step 2: Install Docker Desktop**

1. In your web browser, go to **https://www.docker.com/products/docker-desktop/**.
2. Click **Download Docker Desktop** and choose the build that matches Step 1: **Mac – Apple Silicon** or **Mac – Intel Chip**. The file `Docker.dmg` (about 0.5–1 GB) downloads to your **Downloads** folder.
3. Double-click `Docker.dmg`. In the window that opens, drag the **Docker** icon onto the **Applications** folder icon. Wait for the copy to finish, then close the window. You can eject the Docker disk in Finder's sidebar and delete `Docker.dmg`.
4. Open **Finder** → **Applications** and double-click **Docker**. If macOS asks whether you want to open an app downloaded from the internet, click **Open**.
5. Accept the **Docker Subscription Service Agreement**.
6. When asked how to finish setup, choose **Use recommended settings**, click **Finish**, and enter your Mac password. This step needs an administrator account.
7. Docker asks you to sign in. You can skip this: click **Skip** or **Continue without signing in**. You can also skip the survey that follows.
8. Wait until the Docker Desktop window shows **Engine running** (bottom-left corner) and the whale icon appears in the menu bar at the top of the screen.

On Apple silicon, Docker Desktop may offer to install **Rosetta**. This workflow doesn't need it: the image is built for both processor types. You can install it or skip it.

**License:** Docker Desktop is free for personal use, education, non-commercial open-source projects, and small organizations. Larger organizations may need a paid Docker subscription. If unsure, check with your IT department.

### **Step 3: Give Docker enough memory**

1. In Docker Desktop, click the **gear icon** (Settings, top-right) → **Resources** → **Advanced**.
2. Set **Memory limit** to at least **12 GB** if your Mac has 16 GB, or about three quarters of your Mac's memory if it has more. If your Mac has only 8 GB, set 6 GB: the example runs will open, but new runs may be stopped for lack of memory.
3. Click **Apply & restart**.

You can close the Docker Desktop window afterwards. Docker keeps running in the menu bar, and the launcher starts it when needed.

### **Step 4: Make a folder for the project**

Make a folder named `JGI` in your **home folder**, the folder with your user name:

1. In **Finder**, choose **Go** → **Home** in the menu bar.
2. Choose **File** → **New Folder** and name it `JGI`.

Its full path is `/Users/<your user name>/JGI`, written `~/JGI` below.

Do **not** put the project on the Desktop or in Documents or Downloads, in iCloud Drive, Dropbox, OneDrive, or Box folders, or on an external or network drive. Sync services can move files off the disk while the workflow uses them. macOS also asks for extra permissions for Desktop, Documents, and Downloads. Docker Desktop can read your home folder without any extra setup.

### **Step 5: Download and unzip the project**

1. Download the zip from the link you received. It goes to your **Downloads** folder.
2. Double-click the zip in Finder. macOS unpacks it into a folder named `project_data` next to the zip.
3. Drag the `project_data` folder into `~/JGI`. You can delete the zip afterwards.

You should now have:

```text
~/JGI/project_data/
├── input_data/
│   ├── start.command          ← you double-click this
│   ├── docker-compose.yml
│   ├── link_table.csv
│   ├── config/                ← the analysis settings
│   └── raw_data/              ← transcriptomics and metabolomics data
└── output_data/
    ├── cache/
    └── Calhoun_503256_Porphyridium/   ← the example runs (and your own runs later)
```

Keep this structure. Don't rename or move the folders inside `project_data`, and keep `start.command` and `docker-compose.yml` together in `input_data`.

**Or, in Terminal** (Applications → Utilities → Terminal):

```sh
mkdir -p ~/JGI
ditto -x -k ~/Downloads/Calhoun_503256_Porphyridium_project_data.zip ~/JGI
```

### **Step 6: Start the workflow**

macOS marks downloaded files, and refuses to open a downloaded `start.command` from an unknown developer. Remove that mark once. Open **Terminal** (Applications → Utilities → Terminal), paste this line, and press Return:

```sh
xattr -dr com.apple.quarantine ~/JGI/project_data
```

It prints nothing when it works. You can close Terminal.

**Then start the workflow:** in Finder, open `~/JGI/project_data/input_data` and double-click **`start.command`**.

A Terminal window opens and:

1. starts Docker Desktop if it isn't running,
2. downloads the workflow image (about 3 GB). The first time this takes several minutes; later starts only check for updates,
3. starts the workflow and opens **JupyterLab** in your web browser.

**Leave that Terminal window open while you work.** Closing it stops the workflow.

If no browser tab opens, copy the link printed in the Terminal window (it starts with `http://127.0.0.1:8888/lab?token=`) into your browser.

If you skipped the `xattr` line and macOS says *"Apple could not verify 'start.command'…"*, click **Done**. Then go to **System Settings** → **Privacy & Security**, scroll down to the message about `start.command`, click **Open Anyway**, and confirm with your password.

### **Step 7: Open the example runs in the explorer**

The example runs are finished. Each opens in an interactive explorer in your browser.

1. In JupyterLab, choose **File** → **New** → **Terminal**.
2. List the runs:

   ```bash
   jgi-integrate list
   ```

   Each row is one run, named by two codes (hashes): its data-processing hash and its analysis hash.

3. Open one run, using the two hashes from its row (for example `-d a97636a2 -a 56ca7d47`):

   ```bash
   jgi-integrate explore -d <data-processing hash> -a <analysis hash>
   ```

4. When it prints `Explorer running at http://localhost:8050`, open **http://localhost:8050** in a new browser tab.

The explorer's tabs walk through the results. The **Methods** tab describes how each result was computed. To switch runs, press **Ctrl+C** in the JupyterLab terminal, then run `jgi-integrate explore` with the other run's hashes and reload the browser tab. Only one explorer can run at a time.

The run's tables (CSV) and figures (PDF) are also ordinary files on your Mac, in `~/JGI/project_data/output_data/Calhoun_503256_Porphyridium/Dataset_Processing--<hash>/Analysis--<hash>/`. You can open them in Finder, Excel, or Preview, but don't edit or re-save them there. The explorer rebuilds its data when the files it was built from change.

### **Step 8 (optional): Make your own run**

1. In JupyterLab's file browser (left panel), open `input_data/config/analysis.yml` and change the settings you want. Save it (**⌘S**).
2. In a JupyterLab terminal, run:

   ```bash
   jgi-integrate run
   ```

   For this project it takes about 10–20 minutes. Changed settings produce a new pair of hashes, so the example runs are kept, never overwritten.

3. When it finishes, it prints the `jgi-integrate explore …` command for the new run. Paste it to open the run, as in Step 7.

Alternatively, open `workflow.ipynb` in JupyterLab and run all its cells. This runs the same workflow, with the figures shown in the notebook.

### **Step 9: Stop and restart**

- **To stop:** press **Ctrl+C** in the Terminal window that `start.command` opened, or close that window. Your files in `input_data` and `output_data` are kept. You can also quit Docker Desktop from the whale icon in the menu bar.
- **To start again:** double-click `start.command`. You don't need the `xattr` line again.

### **Sending results back**

To share a run you made, zip its project results folder in Terminal and send the zip as before:

```sh
cd ~/JGI/project_data/output_data
ditto -c -k --norsrc --keepParent Calhoun_503256_Porphyridium my_runs.zip
```

### **Troubleshooting**

| Message or problem | What to do |
|---|---|
| *"Apple could not verify 'start.command'…"* or *"cannot be opened"* | Run the `xattr` line from Step 6, or use **Open Anyway** (Step 6). |
| *"Docker is not installed"* | Install Docker Desktop (Step 2). It must be in the **Applications** folder. |
| *"Docker is not running"* or *"could not start Docker Desktop"* | Open Docker Desktop from Applications, wait for **Engine running**, then double-click `start.command` again. |
| *"port 8888 (or 8050) is already in use"* | Another JupyterLab, or an earlier `start.command` window, is still running. Close it (or quit the other Jupyter program), then try again. Restarting the Mac also clears it. |
| *"denied"* or *"unauthorized"* while downloading | Docker is using an old saved login. In Terminal run `docker logout ghcr.io`, then try again. |
| No browser tab opens | Copy the `http://127.0.0.1:8888/lab?token=…` link from the Terminal window into your browser. |
| A run stops with *"Killed"* or exit code 137 | Docker ran out of memory. Raise the memory limit (Step 3) and rerun. Finished stages are not recomputed. |
| *"Address already in use"* from `jgi-integrate explore` | An explorer is already running. Press **Ctrl+C** in the terminal where it runs (or restart via `start.command`). |
| The explorer says it is building its data | The run's data changed or came from another workflow version. Wait a few minutes; it opens when done. |
| Disk is full | In Docker Desktop, open **Troubleshoot** (bug icon) → **Clean / Purge data**. This deletes Docker's images, not your project files. The next start downloads the image again. |

### **Uninstalling**

1. Open Docker Desktop → **Troubleshoot** (bug icon, top-right) → **Uninstall**. Then drag **Docker** from Applications to the Trash.
2. Delete `~/JGI` if you no longer need the project and its results.
