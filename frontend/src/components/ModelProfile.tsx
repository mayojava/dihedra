import { Boxes, Brain, Layers3, Info } from "lucide-react";
import type { ModelProfileData, ProfileBasis, ProfileFact } from "../types";

const basisLabels: Record<ProfileBasis, string> = {
  checkpoint: "Checkpoint metadata",
  publisher: "Publisher-declared",
  inferred: "Inferred",
  unknown: "Unknown",
  conflict: "Conflicting evidence",
};
const fields = [
  { key: "architecture", title: "Architecture", Icon: Layers3 },
  { key: "structure", title: "Expert structure", Icon: Boxes },
  { key: "reasoning", title: "Reasoning support", Icon: Brain },
] as const;
const unknown: ProfileFact = {
  value: null,
  label: "Unknown",
  basis: "unknown",
  evidence: [],
  summary: "No profile evidence is available for this checkpoint yet.",
};
function evidenceURL(url?: string) {
  if (!url) return undefined;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" && parsed.hostname === "huggingface.co"
      ? url
      : undefined;
  } catch {
    return undefined;
  }
}

export function ModelProfile({
  profile,
  compact = false,
  id,
}: {
  profile?: ModelProfileData;
  compact?: boolean;
  id: string;
}) {
  return (
    <section
      id={id}
      className={`la-profile ${compact ? "la-profile--compact" : ""}`}
      aria-labelledby={`${id}-title`}
    >
      <div className="la-profile-heading">
        <div>
          <span className="la-eyebrow" id={`${id}-title`}>
            Model Profile
          </span>
          <p>What the evidence tells us.</p>
        </div>
        <Info aria-hidden="true" />
      </div>
      <div className="la-profile-grid">
        {fields.map(({ key, title, Icon }) => {
          const field = profile?.[key] || unknown;
          return (
            <article
              className="la-profile-card"
              key={key}
              data-profile-field={key}
            >
              <div className="la-profile-cardhead">
                <span>
                  <Icon aria-hidden="true" />
                  {title}
                </span>
                <span className="la-profile-basis" data-basis={field.basis}>
                  {basisLabels[field.basis]}
                </span>
              </div>
              <h3>{field.label}</h3>
              {!compact && (
                <p className="la-profile-description">{field.summary}</p>
              )}
              <details className="la-profile-evidence">
                <summary>
                  {field.evidence.length
                    ? `View evidence · ${field.evidence.length}`
                    : "Why unknown?"}
                  <span className="la-sr-only"> for {title.toLowerCase()}</span>
                </summary>
                {compact && (
                  <p className="la-profile-description">{field.summary}</p>
                )}
                {field.evidence.length ? (
                  <ol>
                    {field.evidence.map((item, index) => {
                      const url = evidenceURL(item.url);
                      return (
                        <li key={index}>
                          <div className="la-profile-source">
                            <strong>
                              {url ? (
                                <a href={url} target="_blank" rel="noreferrer">
                                  {item.source} ↗
                                </a>
                              ) : (
                                item.source
                              )}
                            </strong>
                            <span>{basisLabels[item.kind]}</span>
                          </div>
                          <code>{item.field}</code>
                          <pre>{item.value}</pre>
                        </li>
                      );
                    })}
                  </ol>
                ) : (
                  !compact && <p>{field.summary}</p>
                )}
              </details>
            </article>
          );
        })}
      </div>
      {profile?.notes?.map((note, i) => (
        <p className="la-profile-note" key={i}>
          {note}
        </p>
      ))}
      {profile?.provenance?.repo_id && (
        <p className="la-profile-provenance">
          Source: {profile.provenance.repo_id}
          {profile.provenance.revision && (
            <>
              {" "}
              · revision <code>{profile.provenance.revision.slice(0, 7)}</code>
            </>
          )}
        </p>
      )}
      <p className="la-profile-footnote">
        Classification describes the model. Inference and capture availability
        are checked separately.
      </p>
    </section>
  );
}
