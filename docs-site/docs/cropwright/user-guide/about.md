---
sidebar_position: 40
title: About, version and license
---

# About, version and license

Select the Cropwright mark in the top bar, or **About** in the account menu, to open the About
dialog. It is the same in the Library and in the Projects workspace, and it shows:

- what the two parts of the app are: the **Library** (your photos and videos) and the **Projects
  workspace** (labeling your own images and training a detector);
- what you are running: the release, the commit it was built from, when it was built, the API
  version and whether face recognition is on. **Copy version details** puts the same facts on the
  clipboard as plain text, for a bug report;
- the license (GNU AGPL, version 3 or later), the copyright line, and links to the full license text,
  the source code, the documentation and the third-party notices.

The server serves all of it (`GET /curation/about`, plus `/curation/about/license` and
`/curation/about/notices` as plain text), so the page always matches the build that answers. The
same details are under Settings, **System status**, and the sign-in page carries a footer with the
version, the license and the source link, because the AGPL (section 13) offers the source to a
person who uses the program over a network, signed in or not.

A commit and a build time appear only for an image built by `scripts/release/build_and_publish.sh`,
which passes `OP_BUILD_VERSION` and `OP_BUILD_DATE` (and `OP_BUILD_SHA`) as build arguments; a
development build shows the `VERSION` file and "Not recorded".
