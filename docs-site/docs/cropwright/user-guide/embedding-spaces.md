---
sidebar_position: 8
title: Embedding spaces
---

# Embedding spaces (`/p/<project>/settings/embedding-spaces`)

A space is one set of vectors for a target made by one encoder version. The page lists the
project's spaces per target, the encoders the deployment can serve, and builds, promotes and
retires spaces. The routes and refusals are in the
[Embedding spaces guide](../../guides/embedding-spaces.mdx).

## The page

- **Spaces.** One table per target that has spaces: the encoder and size, the role (primary,
  optional, candidate), the status, when it became ready and how many documents hold a vector.
- **Encoders.** The encoders this deployment can serve, with their sizes and license. One that
  cannot be used now says why.
- **Register a space** picks an encoder and a target (and a smaller size when the encoder offers
  one) and starts the build. Pressing it twice does not start two builds.
- **Build progress.** A build that is running shows its job status and the documents done, failed
  and skipped, as the server reports them, until the job ends, whether it was started on this
  page, from the API or from another tab. A space whose last build has ended shows that run's
  status and mode.
- **Restart or backfill** starts a failed or canceled build again, or embeds the documents a
  ready space lacks.
- **Cancel build** stops a running build. Without "abandon" the space stays building and can
  be restarted as a backfill; with it, the space is marked failed and its partial vectors are cleared.
- **Promote** makes a space the primary. The server refuses until the build is complete
  ("not ready").
- **Retire** removes a space that is not the primary, and queues the run that clears its vectors.

Neither the page nor the server compares two spaces: try the candidate's search results against the
primary's before you promote it.
