# **Running a Shared JGI Integration Project on a Mac**

## **Introduction**

You have received a zip file named like `pi-name_jgi-project_keyword_project_data.zip`. It contains the data, the analysis settings, and finished example analyses that you can open in an interactive explorer in your web browser. You need one program: Docker Desktop. The workflow itself downloads automatically the first time you start it. It runs on Unix (Linux, Mac) machines with Apple silicon or Intel processors.

You will need at least 2 GB of free disk space, and internet access the first time you start the workflow.

## **Step 1: Install Docker Desktop**

Download and install Docker Desktop from **https://www.docker.com/products/docker-desktop/**. Open Docker Desktop once after installing to finish its setup. You can skip signing in.

## **Step 2: Unzip the project into a folder in your home folder**

1. Make a new folder on your computer, for example in your home directory at `/Users/<your user name>/` (abbreviated as `~/`) with a unique name, for example `JGI-Integration`.
2. Download the zip from the link you received, and double-click or `unzip` it. The zip will be unpacked into a folder named `project_data`.
3. Move the `project_data` folder into `~/JGI-Integration` (you can delete the zip afterwards)

Don't put the project on the Desktop or in Documents or Downloads, in iCloud Drive, Dropbox, OneDrive, Box, etc., or on an external or network drive. Sync services can move files off the disk while the workflow uses them and may require extra permissions.

You should now have:

```text
~/JGI-Integration/project_data/
├── input_data/
│   ├── start.command
│   ├── docker-compose.yml
│   ├── link_table.csv
│   ├── config/
│   └── raw_data/
└── output_data/
    ├── cache/
    └── pi-name_jgi-project_keyword/
```

Keep this structure. Don't rename or move the folders inside `project_data`, and keep `start.command` and `docker-compose.yml` together in `input_data`.

## **Step 3: Start the workflow**

Open **Terminal** (Applications → Utilities → Terminal) and run:

```sh
cd ~/JGI-Integration/project_data/input_data
./start.command
```

The launcher then does three things:

1. It starts Docker Desktop if it isn't running.
2. It downloads the workflow (about 0.5 GB). The first time you run the start command it will take several minutes; later starts only check for software updates.
3. It starts the workflow and opens **JupyterLab** in your web browser.

**Leave this Terminal window open while you work.** To stop the workflow, press **Ctrl+C** in it, or close the window.

If no browser tab opens, copy the link printed in Terminal into your browser. The link starts with `http://127.0.0.1:8888/lab?token=`.

## **Step 4: Open the example runs in the explorer**

1. In JupyterLab, select **Terminal** from the launch tab or select **File → New → Terminal**.
2. List the runs by executing this command in the JupyterLab **Terminal**:

   ```bash
   jgi-integrate list
   ```

   Each row is one run, named by two codes (hashes): its data-processing hash and its analysis hash.

3. Open one run, using the two hashes from its row (for example `-d a97636a2 -a 56ca7d47`):

   ```bash
   jgi-integrate explore -d <data-processing hash> -a <analysis hash>
   ```

4. Open the URL listed in the first message, e.g. `Explorer running at http://localhost:8050` (or Cmd-click the link)

The explorer's tabs walk through the results. The **Methods** tab describes how each result was computed.

To switch runs, follow these steps (only one explorer can run at a time).

1. Press **Ctrl+C** in the JupyterLab terminal that is running the `explore` command.
2. Run `jgi-integrate explore -d <data-processing hash> -a <analysis hash>` with the other run's hashes (you can see them with the `list` command or just in the JupyterLab file sidebar).
3. Reload the browser tab.

## **Step 5 (optional): Make your own run**

1. In JupyterLab's file browser (left panel), open `input_data/config/analysis.yml` or `input_data/config/data_processing.yml` and change the settings you want (make sure the files are saved).
2. In a JupyterLab terminal, run:

   ```bash
   jgi-integrate run
   ```

   A run takes about 5–20 minutes, depending on settings. The configuration changes you made produce a new pair of hashes, so existing runs are kept, not overwritten.

3. When it finishes, it prints the `jgi-integrate explore …` command for the new run. Run that command in a Terminal to open new the run, as in Step 4.

**Note:** if a run stops with *"Killed"* or exit code 137, Docker ran out of memory. In Docker Desktop, open **Settings → Resources** and raise the memory limit (try raising it to 75% of your compouter's memory) and re-run.

## **Your results are on your computer**

The `project_data` folder on your computer is shared with the workflow (Docker mounts it into the container), so everything a run writes lands directly in `~/JGI-Integration/project_data/output_data/` and can be accessed after the container stops. Each run's tables (CSV) and figures (PDF) are in `output_data/pi-name_jgi-project_keyword/Dataset_Processing--<hash>/Analysis--<hash>/`.

You can open these files in Excel or Preview, copy a file elsewhere (outside of `output_data`) first if you want to edit it.

## **Troubleshooting**

| Message or problem | What to do |
|---|---|
| *"permission denied"* or *"cannot be opened"* for `./start.command` | Run it with `bash start.command` instead. |
| *"Docker is not installed"* | Install Docker Desktop (Step 1). It must be in the **Applications** folder. |
| *"Docker is not running"* or *"could not start Docker Desktop"* | Open Docker Desktop from Applications, wait until it says the engine is running, then run `./start.command` again. |
| *"port 8888 (or 8050) is already in use"* | Another JupyterLab, or an earlier `start.command` window, is still running. Close it (or quit the other Jupyter program), then try again. Restarting your computer also clears it. |
| *"denied"* or *"unauthorized"* while downloading | Docker is using an old saved login. In Terminal run `docker logout ghcr.io`, then try again. |
| No browser tab opens | Copy the `http://127.0.0.1:8888/lab?token=…` link from Terminal into your browser. |
| *"Address already in use"* from `jgi-integrate explore` | An explorer is already running. Press **Ctrl+C** in the JupyerLab terminal where it runs. |
| The explorer says it is building its data | The run's data changed or came from another workflow version. Wait a few minutes; it opens when done. |
