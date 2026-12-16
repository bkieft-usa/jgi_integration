# JupyterLab server settings for the workflow image (copied to ~/.jupyter/jupyter_server_config.py).
c = get_config()  # noqa: F821

# Listen on all interfaces inside the container, so the published port works. docker-compose publishes it on
# the host's 127.0.0.1 only, so JupyterLab is not reachable from other machines.
c.ServerApp.ip = "0.0.0.0"
c.ServerApp.port = 8888
c.ServerApp.open_browser = False            # start.command opens the browser on the host

# Delete files outright: the container has no trash, and the project folders are mounted from the host.
c.FileContentsManager.delete_to_trash = False

# Let notebooks send large outputs (e.g. interactive figures) without being throttled.
c.ZMQChannelsWebsocketConnection.iopub_data_rate_limit = 10000000
c.ZMQChannelsWebsocketConnection.iopub_msg_rate_limit = 1000000
c.ZMQChannelsWebsocketConnection.rate_limit_window = 20
