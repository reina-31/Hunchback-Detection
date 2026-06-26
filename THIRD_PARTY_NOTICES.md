# Third-party notices

This project depends on third-party open source software and externally hosted model/runtime assets.

## Direct dependencies

- Electron, installed as the `electron` dev dependency. Electron is licensed under MIT.
- MediaPipe Tasks Vision, loaded from jsDelivr as `@mediapipe/tasks-vision@0.10.21`. MediaPipe is licensed under Apache-2.0.
- MediaPipe Face Landmarker task model, loaded from Google-hosted MediaPipe model storage.

## Transitive npm dependencies

The npm dependency tree is recorded in `package-lock.json`. The lockfile currently contains packages under MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, and `(MIT OR CC0-1.0)` licenses.

Do not commit `node_modules/`; install dependencies locally with:

```powershell
npm install
```

## Notes for redistribution

If you publish packaged desktop builds, include the relevant third-party license notices for Electron, Chromium, MediaPipe, and npm dependencies in the distributed artifact.
