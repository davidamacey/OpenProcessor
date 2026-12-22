import React from 'react';
import clsx from 'clsx';
import roadmapData from '@site/src/data/roadmap.json';
import styles from './styles.module.css';

type Release = {
  version: string;
  headline: string;
  stage: string;
  summary: string;
  items: string[];
};

const STAGE_LABEL: Record<string, string> = {
  shipped: 'Shipped',
  next: 'Planned',
  later: 'Later',
  research: 'Research',
  parked: 'Parked',
};

/**
 * Lists and counts of the roadmap. `src/data/roadmap.json` is generated from the
 * feature index in `docs/design/README.md` by `scripts/docs/build_roadmap.py`.
 */
export default function RoadmapView(): React.JSX.Element {
  const releases = roadmapData.releases as Release[];
  return (
    <div className={styles.timeline}>
      <p className={styles.note}>{roadmapData.note}</p>
      {releases.map((r) => (
        <div key={r.version} className={styles.release}>
          <div className={styles.releaseHeader}>
            <span className={clsx(styles.stage, styles[`stage-${r.stage}`])}>
              {STAGE_LABEL[r.stage] ?? r.stage}
            </span>
            <h2>
              {r.version} ({r.items.length})
            </h2>
          </div>
          <h3>{r.headline}</h3>
          <p>{r.summary}</p>
          <ul>
            {r.items.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  );
}
