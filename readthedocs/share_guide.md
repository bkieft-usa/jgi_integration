# **Sharing a Project with a Collaborator (macOS)**

## **Introduction**

This guide is for the analyst who packages a finished project for a collaborator on a Mac (Apple silicon or Intel). You send one zip file of the project's `project_data` folder. It holds the raw data, the configuration, the launcher (`start.command`), and the example runs in `output_data`. The collaborator installs Docker Desktop, unzips the folder, and runs `./start.command` in Terminal. The workflow code comes with the Docker image, so they do not need this repository, Python, or Git.

Send the collaborator the download link and [user_guide.md](user_guide.md), their step-by-step instructions.

The commands use the Calhoun project (`Calhoun_503256_Porphyridium`) as the example. For another project, replace that name.

**What the collaborator will need:** a Mac with Apple silicon or an Intel processor, preferably with 16 GB of RAM or more, and at least 5 GB of free disk space. Docker Desktop takes about 2 GB, the workflow image 1.4 GB (a 0.5 GB download), the unzipped project about 0.5 GB, and each new run about 0.25 GB. They also need permission to install Docker Desktop, and internet access the first time they start the workflow.

## **Step 1: Publish the code that made the example runs**

The collaborator's computer downloads the workflow code as the published image `ghcr.io/bkieft-usa/jgi-integration`. That image must contain the code that made the runs you send. Runs made with the `:dev` image use your local checkout, including uncommitted changes, so an older published image may not be able to read their results.

1. Commit and push your changes to `main`.
2. Tag a release and push the tag (use the next unused version number):

   ```sh
   cd /path/to/jgi_integration
   git tag v1.0.0
   git push origin v1.0.0
   ```

3. On GitHub, open the repository's **Actions** tab. Wait until the image workflow for the tag shows a green check. That run publishes the images `:1.0.0` and `:1.0` for both Apple silicon (arm64) and Intel (amd64).

**Optional:** rerun the example runs with the released image (`tag=1.0.0 ./start.command`, then `jgi-integrate run -d <D> -a <A> --overwrite` for each run). Each run's `run_manifest.json` then records the commit that made it. Runs made with the `:dev` image record no commit (`"git_sha": null`).

## **Step 2: Make a clean copy of the project folder**

Package a copy, never your working folder. The copy leaves out your developer files and Finder's hidden `.DS_Store` files.

```sh
mkdir -p ~/share_staging
cd /path/to/projects/Calhoun_503256_Porphyridium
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

## **Step 3: Fix the image version in the shared launcher**

By default, `start.command` downloads the newest image (`:latest`) every time it starts. Set the copy you send to the release from Step 1. Your later code changes then can't change the collaborator's results or stop their copy from opening the runs:

```sh
cd ~/share_staging/project_data/input_data
sed -i '' 's/tag="${tag:-latest}"/tag="${tag:-1.0.0}"/' start.command
grep -n 'tag:-' start.command       # the second line now reads: tag="${tag:-1.0.0}"
ls -l start.command                 # still -rwxr-xr-x
```

## **Step 4: Zip the folder**

Use `ditto`. It stores the file permissions, so `start.command` stays executable. It also stores the file dates, so the explorer bundles stay current and open without being rebuilt. It adds no `__MACOSX` folder.

```sh
cd ~/share_staging
ditto -c -k --norsrc --noextattr --noqtn --noacl --keepParent project_data Calhoun_503256_Porphyridium_project_data.zip
ls -lh Calhoun_503256_Porphyridium_project_data.zip
```

The Calhoun zip is about 110 MB (about 430 MB unzipped).

## **Step 5: Test the zip yourself**

Test the zip the same way the collaborator will use it:

1. Finish your own work first. `start.command` replaces any running container named `jgi-integration` and needs ports 8888 and 8050.
2. Unzip into a new folder: `mkdir ~/share_test && ditto -x -k ~/share_staging/Calhoun_503256_Porphyridium_project_data.zip ~/share_test`.
3. Follow Steps 3 and 4 of [user_guide.md](user_guide.md), with `~/share_test/project_data` in place of `~/JGI-Integration/project_data`. Check that each example run opens in the explorer within seconds. If the explorer logs "building it now", the copy is out of step with the image (see Step 1).
4. Stop the container (**Ctrl+C**), then delete `~/share_test`.

## **Step 6: Send it**

The zip is too large for email. Upload it to a file-sharing service (Box, Google Drive, or Dropbox), and send the collaborator:

- the download link,
- [user_guide.md](user_guide.md),
- the hashes of the example runs, so they know which runs are the examples (`jgi-integrate list` also shows them),
- the `readthedocs/` guides (send the folder: they link to each other). `explorer.md` and `output_files_explained.md` explain the explorer and the result files; `run.md` and the three `*_config_parameters_explained.md` references are for their own runs.

The zip contains unpublished raw data, so share it only as your project's data agreement allows.
