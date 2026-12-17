# **Running a Shared JGI Integration Project on a Mac**

## **Introduction**

You have received a zip file named like `pi-name_jgi-project_keyword_project_data.zip`. It contains the data, the analysis settings, and finished example analyses that you can open in an interactive explorer in your web browser. You need one program: Docker Desktop. The workflow itself downloads automatically the first time you start it. It runs on Unix (Linux, Mac) machines with Apple silicon or Intel processors.

You will need up to 3 GB of free disk space, and internet access the first time you start the workflow.

## **Step 1: Install Docker Desktop**

Download and install Docker Desktop from **https://www.docker.com/products/docker-desktop/**. Open Docker Desktop once after installing to finish its setup. You can skip signing in.

## **Step 2: Unzip the project into a folder in your home folder**

1. Make a new folder on your computer, for example in your home directory at `/Users/<your user name>/` (abbreviated as `~/`) with a unique name, for example `JGI-Integration`.
2. Download the zip from the link you received, and double-click or `unzip` it. The zip will be unpacked into a folder named `project_data`.
3. Move the `project_data` folder into `~/JGI-Integration` (you can delete the zip afterwards)

Don't put the project on the Desktop or in Documents or Downloads, in iCloud Drive, Dropbox, OneDrive, Box, etc., or on an external or network drive. Sync services can move files off the disk while the workflow uses them and may require extra permissions.

Your folder should look like this. **Don't rename or move the folders inside `project_data`**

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

## **Step 3: Start the workflow**

In a command line interface (CLI), run these two lines in order:

```sh
cd ~/JGI-Integration/project_data/input_data # where you placed the project_data dir
./start.command # this is a launcher script to run the software
```

The launcher then does three things:

1. It starts Docker Desktop if it isn't running.
2. It downloads the workflow as a Docker image (about 0.5 GB). *Note: The first time you run the start command it will take several minutes; later starts will only check for software updates.*
3. It starts the workflow and automatically opens **JupyterLab** in your web browser.

**Leave this CLI window open while you work.** To stop the workflow, press **Ctrl+C** in it, or close the CLI window.

If no browser tab opens, copy the link printed in CLI output into your browser. The link starts with `http://127.0.0.1:8888/lab?token=`.

## **Step 4: Open the example runs in the explorer**

1. In JupyterLab, click the **Terminal** icon in the launch tab (under **Other**) or select **File → New → Terminal**.
2. List the example (parameter default) runs provided in the zip by executing this command in the JupyterLab Terminal:

   ```bash
   jgi-integrate list
   ```

   Each row is one analysis run containing the workflow results, named by two 8-character codes (hashes): its data-processing hash and its analysis hash. The codes are a shortened version of the parameter configuration files, so whenever you change parameters a new run ouput appears.

3. To explore the results of workflow run, using the two hashes from its row in an `explore` command (for example `-d a97636a2 -a 56ca7d47`):

   ```bash
   jgi-integrate explore -d <data-processing hash> -a <analysis hash>
   ```

4. This command will print a series of messages to the JupyterLab terminal. You can open the explorer by following the URL in the first message, e.g. `Explorer running at http://localhost:8050` (copy-paste into your browser or use an action button [`Cmd` or `Ctrl`] plus click the link).

   Use the explorer's tabs to walk through the results, and check out the **Methods** tab which describes how each result was computed.

5. To switch runs, follow these steps (only one explorer can run at a time).

   1. Press **Ctrl+C** in the JupyterLab terminal that is running the current `explore` command (the same one from step 3).
   2. Run `jgi-integrate explore -d <data-processing hash> -a <analysis hash>` with another run's hashes.
   3. Repeat step 4 or just reload the existing explorer browser tab.

## **Step 5 (optional): Run your own analysis instead of using examples**

1. In JupyterLab's file browser (left panel), open `input_data/config/analysis.yml` or `input_data/config/data_processing.yml` by double-clicking the files and change the settings you want in the JupyterLab file editor (make sure the files are saved).
2. In a JupyterLab terminal, run:

   ```bash
   jgi-integrate run # 'run' will always use the current yml files in input_data/config/
   ```

   A run takes about 5–20 minutes, depending on settings. The configuration changes you made produce a new pair of hashed output folders (and persists the version of the configs you used), so existing results are kept, not overwritten.

   *Note:* if an analysis run stops with *"Killed"* or exit code 137, Docker ran out of memory. In Docker Desktop, open **Settings → Resources** and raise the memory limit (try raising it to 75% of your computer's memory) and re-run.

3. When it finishes, it prints the `jgi-integrate explore …` command to use to open the explorer app for the new run. Run that command in a JupyterLab terminal to open new the run, as in Step 4.

## **Your results are on your computer**

The `project_data` folder on your computer is mounted to the Docker container running the workflow, so everything a run writes lands directly on your compouter's drive (e.g., `~/JGI-Integration/project_data/output_data/`) and can be accessed after the container stops. Each run's tables (CSV) and figures (PDF) are in `output_data/pi-name_jgi-project_keyword/Dataset_Processing--<hash>/Analysis--<hash>/`. 

*Note*: if you want to edit the files in `output_data`, copy them to another location first or the explorer may be disrupted.

*Note*: while you can view/edit/browse tables and figures from an anlaysis run on your local computer from outside the container (and while no container instance is running), you must be in the container (on JupyterLab) to use the explorer tool, which will not work locally.

## **Troubleshooting**

| Message or problem | What to do |
|---|---|
| *"permission denied"* or *"cannot be opened"* for `./start.command` | Run `bash start.command` in the CLI instead. |
| *"Docker is not installed"* | Install Docker Desktop (Step 1). It must be in the **Applications** folder on a Mac. If you are using a Linux machine, ensure Docker Desktop is running (the launcher may not be able to find it for auto starting). |
| *"Docker is not running"* or *"could not start Docker Desktop"* | Open Docker Desktop from Applications, wait until it says the engine is running, then run `./start.command` again. |
| *"port 8888 (or 8050) is already in use"* | Another JupyterLab, an earlier `start.command` window, or another application using those ports is still running. Close it (or quit the other Jupyter program), then try again. Restarting your computer also clears them. |
| *"denied"* or *"unauthorized"* while downloading during the first `start.command` | The launcher pulls the workflow image from GitHub Container Registry, so an old saved login might be that is invalid. The image is public, so in a local CLI run `docker logout ghcr.io`, then try again. |
| No browser tab automatically opens using `start.command` | Copy the `http://127.0.0.1:8888/lab?token=…` link from the local CLI into your browser. |
| *"Address already in use"* from `jgi-integrate explore` | An explorer is already running. Press **Ctrl+C** in the JupyerLab terminal where it runs. |
| The explorer says it is building its data | The run's data changed or came from another workflow version. Wait a few minutes and scan for errors, otherwise it opens when the data rebuild is done. |
