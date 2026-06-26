const { app, BrowserWindow, ipcMain, screen } = require("electron");
const path = require("path");

let mainWindow;
let alertWindow;

function createMainWindow() {
  mainWindow = new BrowserWindow({
    width: 1220,
    height: 820,
    minWidth: 980,
    minHeight: 680,
    title: "头颈姿势提醒",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.loadFile("index.html");
}

function createAlertWindow() {
  const { width } = screen.getPrimaryDisplay().workAreaSize;

  alertWindow = new BrowserWindow({
    width: 360,
    height: 172,
    x: width - 388,
    y: 28,
    frame: false,
    resizable: false,
    show: false,
    skipTaskbar: true,
    alwaysOnTop: true,
    title: "坐姿提醒",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  alertWindow.setAlwaysOnTop(true, "screen-saver");
  alertWindow.loadFile("overlay.html");
}

app.whenReady().then(() => {
  createMainWindow();
  createAlertWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createMainWindow();
      createAlertWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});

ipcMain.on("show-posture-alert", (_event, payload) => {
  if (!alertWindow) return;
  alertWindow.webContents.send("posture-alert-data", payload);
  alertWindow.showInactive();
  alertWindow.moveTop();
});

ipcMain.on("hide-posture-alert", () => {
  alertWindow?.hide();
});

ipcMain.on("overlay-action", (_event, action) => {
  mainWindow?.webContents.send("overlay-action", action);
  alertWindow?.hide();
});
