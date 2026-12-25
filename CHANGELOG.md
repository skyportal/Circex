# Changelog

## Unreleased

Fixes from cross-checking the bot's Fritz uploads against the GCN circulars they
came from. The values matched. What went wrong was which object a value was
posted to, where that object was placed, and when the point was dated.

### Changed

- **A position states its uncertainty.** The regex extractor now reads the error
  quoted beside a position ("statistical uncertainty of 15.4 degrees", "error radius
  of 0.26 deg", "uncertainty of 3 arcmin in radius", IceCube's "(+1.59, -1.35) deg")
  into `Localization.ra_dec_error`. With that, the existing 0.02 deg source guard
  works: a GBM, LAT, GECAM, ECLAIRs, MXT, WXT or IceCube error circle no longer
  becomes a source. When a circular states an error circle first and a fine position
  later (EP's WXT then FXT), the fine one is used.
- **One transient, one id.** Designations are spelled one way
  (`circex.bot.designations`): EP letters lower-case, GRB letter upper-case, `sb` ids,
  and AT/SN names of one TNS object as one id. An aggregated event takes its id
  from its own eventId and subject. Its aliases are linked through circulars that
  name two of them ("EP261216a/GRB 261216B"), and through the SVOM burst id a GRB
  circular quotes. The consumer writes under whichever alias it already posted or
  SkyPortal already has. A name a circular gets wrong is read the way its gather
  reads it: a date one digit off, a missing EP letter, the other mission's prefix,
  a written-in century and an eventId the gather contradicts no longer split an
  event, an FRB's short and TNS names are one id, an EP-WXT trigger number ties a
  circular to its EP designation, and a second same-day SVOM id of the event's GRB
  is another of its names.
- **Gathered circulars about other events are left out.** A citation is not an
  identity, so a comparison circular's position, photometry and redshift stay with
  its own event.
- **Candidates are sources of their own.** A circular about one counterpart
  candidate ("GRB 261201A: LCO optical observations of AT 2026alij") gives that
  candidate its photometry, position and redshift. The poster now creates candidate
  sources, which it never did before. It posts photometry only to a source it
  creates or knows exists. A candidate sitting on the event's own position is
  folded into the event, and so is one with no position that the circulars call
  the event's afterglow or optical counterpart ("the optical afterglow
  GOTO25fzq") or name with it before a subject's colon. When the gather places
  neither, the consumer writes that counterpart to the event's existing source.
  Coordinates a circular about the event gives for the one candidate a paragraph
  names are that candidate's too, and so are a candidate table row's, which the
  event never takes as its own. A redshift whose sentence names a candidate is
  the candidate's. Rows set out under a paragraph ending in a colon belong to the
  candidate it names. When neither the event nor anything SkyPortal holds gives
  the event a source, the consumer writes an event circular's rows to the one
  candidate it names, if that candidate has one (`SkyPortalActions.sole_candidates`).
  A candidate a circular declares not the event's counterpart is never folded
  into it. Neutrino alerts, like GW candidates, get no source of their own and
  take no measurement, and a circular announcing no candidates, or calling one an
  AGN or a quasar, gives that candidate no row, position or redshift. A candidate
  table's rows place each candidate they name, with their own band and epoch
  columns. A candidate the circulars call the event's afterglow outright places
  and takes the event wherever its position came from, one listed under a survey
  name in one table and its TNS name in another is one source, and after a
  restart a candidate on the source SkyPortal holds for the event folds into it.
  A candidate a later circular disowns is never written under the event the run
  once folded it into (`SkyPortalActions.unrelated_candidates`).
- **A retraction withdraws what it withdraws.** One that withdraws the trigger
  ("SVOM trigger sb26121801 is not a GRB") leaves no source, candidate or
  photometry for the event. One that withdraws a counterpart ("Retraction of
  optical counterpart of GCN 45501") takes back the reports it names, or its own
  team's report it cites, and keeps the counterpart found instead. A redshift or a
  position retraction takes back only that value. A subject that only mentions
  someone else's withdrawal ("inside retracted Fermi error-box") is no retraction,
  and a trigger retraction that names and cites nothing of the event withdraws
  only itself. `SkyPortalActions.retracted_ids` lists the ids whose earlier
  photometry a retraction withdraws, with or without a source written.
- **Sources move to better positions, never worse, restart or not.** Positions
  rank by their effective error, which is sent as SkyPortal's `ra_err`/`dec_err`
  when a source is created and with every move. The consumer reads where a source
  sits, and how well, from SkyPortal's record (`stored=` on `process_circular` and
  `run`, the GET `circex consume --live` already made), so a restart no longer
  forgets it. A source moves only onto a strictly better position that agrees
  with the one it has within their errors; a better position far off it moves it
  only when its error is stated and no gathered circular backs the position in
  place. A source held with no stored error never moves. The upsert of a source
  SkyPortal holds sends no position, since SkyPortal would re-index its healpix to
  it. Typographic minute and second marks (′ ″ ’ ”) no longer truncate a
  declination, a position whose two written forms disagree is good to no better
  than their disagreement, coordinates listed under an EP source name are an X-ray
  centroid, and an SVOM burst id dated another day is not the GRB's own.
- **The transient's position, not another object's.** Coordinates introduced as a
  spacecraft or telescope pointing, a field centre, a galaxy, a minor planet or a
  catalogued source are not the transient's, and neither is an IPN annulus
  centre. GW superevents get no event-level source. An optical counterpart a
  sentence finds inside an X-ray circle keeps its own astrometry instead of being
  read as the circle, equally good positions rank by the other circulars'
  positions they lie in, and a gamma-ray localization quoted without its error
  makes no source.
- **Redshifts are the transient's own.** A field or error-box galaxy's, a known
  quasar's, another burst's and a value a circular rules out are not used; the
  value a circular's subject announces wins over the body's first one; and a
  measure or type cue counts only for the value it describes.
- **Epochs.** An observation epoch is never the trigger time. Multi-epoch tables
  keep their epochs in the hybrid. SVOM/VT wide tables and mid-time offset columns
  are read. A date-only epoch is placed at midday with
  `PhotometryExt.obs_mjd_error = 0.5` and flagged to SkyPortal as
  `altdata.obs_mjd_error_days`. Schema version 0.8.0. Each row takes the epoch its
  own line, table row or sentence gives (JD/MJD columns, labelled and bracketed
  epochs, a night completed by the start given later) before the circular's single
  one, and never a discovery, last-upper-limit, cited, pre-trigger or typo date.
- **Values that are not the circular's own are not posted:** magnitudes quoted from
  another circular, archival, catalogue and host magnitudes, galaxy-catalogue
  tables, and predicted fluxes. A filter letter inside "i.e." or a colour index
  is no band, a radio value takes the frequency the circular observed at, and an
  EP-FXT flux takes FXT's band and exposure rather than the WXT trigger's.
- **Consumer dedup.** Distinct epochs of one circular are no longer merged, a
  detection never dedups a limit, and magnitudes must agree within 0.1 mag. Rows
  of one circular stamped at a single epoch still post once, and a stored point
  matches its re-derived row. Two circulars' points are one observation only at
  the same magnitude (0.01) in AB, so two telescopes a few minutes apart both
  post and a session and a restart decide alike, and a later table's reprint of
  a cited circular's magnitudes is not posted again at the new epoch.
- **One routing path.** `circex.consume.routing` (`lookup_ids`, `held_lookup`,
  `route_actions`) holds the consumer's alias resolution, write targets and
  position gate, so a binding such as the SkyPortal plugin routes a circular
  exactly as `process_circular` does.

### Fixed

- Text guards (`circex.extract.guards.apply_text_guards`) run on every bot path. A
  radio row needs a flux-density unit in the circular, so a Fermi-LAT photon flux
  is no longer posted as an ATCA detection. A row whose value appears only where
  the circular describes a source it calls unrelated is dropped. A redshift's
  missing measure is read from its context, so a host photo-z no longer outranks a
  spectroscopic redshift.
- The regex extractor steps around a source a circular explicitly calls unrelated
  (GCN 46400) for both its position and its magnitudes. Only explicit declarations
  count ("we interpret this source to be unrelated"), never hedged or comparative
  wording.

## 0.2.0

The grammar-constrained LLM path and the hybrid router — the system the write-up
describes and the one running in production — were never in 0.1.0. This release
publishes them.

### Changed

- Minimum Python is now 3.12, down from 3.13. SkyPortal pins `>=3.12,<3.13`, and
  circex has to install into the same environment to run as a service alongside it.

### Added

- **`HybridExtractor`** (`circex.extract.hybrid`). Routes each field to whichever
  extractor's failure mode that field tolerates: regex for event identity and
  coordinates, the constrained LLM for photometry, redshift and classification.
- **`LlamaServerExtractor`** (`circex.extract.llm.llama_server`). Grammar-constrained
  decoding against a llama.cpp OpenAI-compatible server, so the sampler cannot emit
  a token that violates the schema. Includes a pruned grammar (72% smaller than the
  full schema), bounded arrays and strings, response caching, and a configurable
  timeout.
- `llm_grammar_schema(require_fields=...)` and `LlamaServerExtractor(require_fields=...)`
  / `CIRCEX_LLAMA_REQUIRE_FIELDS`. Whether the grammar names every field in
  `required` is model-specific: Mistral-7B pads the photometry array with
  fabricated rows when they are required, while Qwen3 returns an empty object when
  they are not. Defaults to off, which is Mistral's behaviour.
- `LlamaServerExtractor(api_key=...)` / `CIRCEX_LLAMA_API_KEY`. Sends a bearer
  token, for a server reached over the internet rather than an ssh tunnel. Omitted
  entirely when unset, so a localhost server is unaffected.
- `SkyPortalActions.extractions` — the extractions a bundle was built from. Callers
  needing a field with no place in the SkyPortal write bundle (event designations,
  classification) no longer have to run the extractor a second time.

### Fixed

- Improved SVOM handling: the coordinate parser now reads both notations SVOM
  circulars use, a combined `R.A., Dec.` label and a split-line
  `R.A. (J2000)` / `Dec. (J2000)` pair.
- The ZTF/GROWTH single-candidate counterpart table is now parsed.
- A source is created from the event name and position rather than from whichever
  photometry rows survive, so a named, positioned counterpart with unpostable
  photometry is still a source.
- `LlamaServerExtractor` no longer caches an extraction produced by a transport
  failure, which would otherwise poison the cache and be silently skipped on re-run.
- Event names now match across prefix whitespace during eval (`GRB971214` ==
  `GRB 971214`).

## 0.1.0

Initial release: regex baseline, Ollama and Claude extractors, the schema, the
eval harness, the MCP-style server, and the SkyPortal ingestion path.
