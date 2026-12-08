import React from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';

/**
 * One interactive architecture diagram, embedded in a docs page.
 *
 * `id` is the file name (without `.html`) in `static/architecture/`. The sources are the specs in
 * `architecture-diagrams/specs/`; regenerate with `scripts/generate-architecture-diagrams.sh`.
 */
export default function ArchitectureDiagram({
  id,
  title,
  height = 900,
}: {
  id: string;
  title: string;
  height?: number;
}): React.JSX.Element {
  const src = useBaseUrl(`/architecture/${id}.html`);
  return (
    <iframe
      src={src}
      title={title}
      loading="lazy"
      style={{
        width: '100%',
        height: `${height}px`,
        border: '1px solid var(--ifm-color-emphasis-300)',
        borderRadius: '8px',
      }}
    />
  );
}
