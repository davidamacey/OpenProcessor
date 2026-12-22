import React from 'react';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import useBaseUrl from '@docusaurus/useBaseUrl';
import {siteConfig} from '@site/site.config';
import styles from './styles.module.css';

/**
 * The hero video, replaced by the GIF when the browser cannot play it. Content inside `<video>` is shown only
 * by a browser with no video support at all, so a source that fails is caught here.
 */
function HeroDemo({video, gif, alt}: {video: string; gif: string; alt: string}): React.JSX.Element {
  const videoSrc = useBaseUrl(video);
  const gifSrc = useBaseUrl(gif);
  const player = React.useRef<HTMLVideoElement>(null);
  const [failed, setFailed] = React.useState(false);

  React.useEffect(() => {
    // The source can fail before React is listening.
    if (player.current?.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) {
      setFailed(true);
    }
  }, []);

  return (
    <div className={styles.heroDemo}>
      {failed ? (
        <img src={gifSrc} alt={alt} />
      ) : (
        <video ref={player} aria-label={alt} autoPlay loop muted playsInline controls>
          <source src={videoSrc} type="video/webm" onError={() => setFailed(true)} />
          <img src={gifSrc} alt={alt} />
        </video>
      )}
    </div>
  );
}

export default function Hero(): React.JSX.Element {
  const {siteConfig: docusaurusConfig} = useDocusaurusContext();
  return (
    <header className={styles.hero}>
      <div className="container">
        <div className={styles.badges}>
          <span className={styles.badge}>{siteConfig.license}</span>
          <span className={styles.badge}>Self-hosted</span>
          <span className={styles.badge}>Domain-agnostic</span>
        </div>
        <h1 className={styles.title}>{docusaurusConfig.title}</h1>
        <p className={styles.tagline}>{docusaurusConfig.tagline}</p>
        {siteConfig.heroDemo && <HeroDemo {...siteConfig.heroDemo} />}
        <div className={styles.actions}>
          <Link className="button button--primary button--lg" to="/docs/getting-started/introduction">
            Get started
          </Link>
          <Link className="button button--secondary button--lg" to={siteConfig.githubRepo}>
            View on GitHub
          </Link>
        </div>
      </div>
    </header>
  );
}
