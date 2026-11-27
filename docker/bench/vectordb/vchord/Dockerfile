# VectorChord for the vector benchmark: the product's pinned pgvector image plus the maintained
# fork's release package (https://github.com/pgsty/vchord, release 1.5.0, 2026-11-24; AGPL-3.0).
# TensorChord's own image is unmaintained (last release 1.1.1) and ships an older PostgreSQL 18
# minor, so it is not used. Same method as Immich's postgres image: FROM the pgvector image, add
# the .deb.
#
# The package depends on the distribution's postgresql-18-pgvector package, which this image does
# not register (pgvector is built from source here), so the files are unpacked with dpkg-deb -x
# instead of installed through dpkg. The download is checked against the SHA-256 the release
# publishes (postgresql-18-vchord_1.5.0-1_amd64.deb.sha256).
FROM pgvector/pgvector:0.8.7-pg18-trixie@sha256:ab49524d18df7200b74ac9a475e1db6297fc1eb57da4c214c63d10ecc4b754fa

ADD --checksum=sha256:35f311f4015b82d8f375dbb93bbe6137c75618a69bb08bfcc019226c182ed99d \
    https://github.com/pgsty/vchord/releases/download/1.5.0/postgresql-18-vchord_1.5.0-1_amd64.deb \
    /tmp/vchord.deb

RUN dpkg-deb -x /tmp/vchord.deb / && rm /tmp/vchord.deb

# The postgres image starts as root only to chown the data folder and drop to this user through
# gosu; it supports running as postgres from the start (the docker-library/postgres "arbitrary
# --user" mode), so the final stage never runs as root. The data volume is created owned by postgres.
USER postgres
