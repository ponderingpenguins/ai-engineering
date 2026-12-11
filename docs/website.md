# Project website

The live site is at https://valteswhatsthepoint.com/. We upload the contents of `site/` over SFTP to the `public/` folder on the server.

The site in `site/` is a static page, and both models run in the visitor's browser, so no inference server is needed. It is plain HTML, CSS and JavaScript with no build step, and any static host can serve it. The libraries load from the jsDelivr CDN: three.js for the 3D point cloud, GSAP for scroll animation, onnxruntime-web for inference and h5wasm for reading HDF5 files. The Python scripts in `scripts/demo/` export the PyTorch checkpoints to ONNX and prepare the demo recordings. The repo has no automated deploy, so we upload changed files by hand.

The RNN (CNN + GRU, about 131k parameters, 808 KB) takes about 24 ms per 16-frame window, and PointNet (about 27k parameters, 112 KB) takes about 0.2 ms. We measured this in the browser on a 12-core Mac, with one WASM thread and no GPU. We did not test other hardware, but any current laptop or phone with a modern browser should run these models. The demo needs 4 to 9 MB of data per recording and a few hundred milliseconds to load the RNN.
