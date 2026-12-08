# OpenProcessor (with Cropwright): listing text

Shared by every marketplace form. A vendor form may need it cut shorter; the order stays.

## Name

OpenProcessor (with Cropwright)

## Short description

A photo library and dataset workspace that runs on your own GPU server: find a person or a thing in half a million photos, organise them, label your own classes and train a model on them.

## Description

OpenProcessor reads your photos on an NVIDIA GPU once and makes them searchable by meaning, by face, by text in the picture and by place. Cropwright, the web app that comes with it, is the library on one side and a workspace on the other: group the detected objects into clusters, label a cluster once, and train your own detector on the result.

- Needs a GPU plan with at least 4 GB of GPU memory (6 GB or more recommended). It refuses to install on a machine without one and says so on the login banner.
- First start pulls the images and builds the model engines for this GPU: expect tens of minutes.
- Sign-in is required on every page. The owner's one-time setup link is shown only on the server's login banner (SSH or the provider console).
- Free and open source (AGPL-3.0-or-later). Source: https://github.com/davidamacey/OpenProcessor

## Licence notice (shown on the listing and on the box)

The software is AGPL-3.0-or-later. It uses models under their own licences: PE-Core and PP-OCR (Apache-2.0), YOLO (AGPL-3.0), InsightFace SCRFD and ArcFace for faces (the weights are for non-commercial research use only), and, only if chosen, MobileCLIP2 (Apple research licence). Check each before any commercial use. The list with links is in `/usr/share/doc/openprocessor/model-licences.txt` on the box and in `ATTRIBUTION.md`.

## First login

1. Open the box's address shown on the login banner (the first visit shows a browser warning: the certificate is made by the box).
2. Open the one-time setup link from the banner and choose a password.
3. Terminate the server when done: a stopped server still bills its disks.
