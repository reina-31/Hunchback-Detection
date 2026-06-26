const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("desktopAlert", {
  isAvailable: true,
  show: (payload) => ipcRenderer.send("show-posture-alert", payload),
  hide: () => ipcRenderer.send("hide-posture-alert"),
  onAction: (callback) => {
    ipcRenderer.on("overlay-action", (_event, action) => callback(action));
  },
  sendAction: (action) => ipcRenderer.send("overlay-action", action),
  onAlertData: (callback) => {
    ipcRenderer.on("posture-alert-data", (_event, payload) => callback(payload));
  },
});
