# Prepare notebooks and galleries on GitHub, publish on Read the Docs

GitHub Actions executes notebooks and gallery examples for the published
`latest` documentation. Pull request previews render directly on RTD without
restoring artifacts or executing notebook cells and gallery scripts.
RTD installs the documentation dependencies, retrieves the prepared sources for
its exact commit, verifies them and renders the integrated Sphinx site.

The two execution jobs run in parallel in `docs-artifact-prototype.yml`. Its
render job checks that their results build together, including the released NMR
plugin. Failed execution or strict rendering prevents publication. Every build
executes fresh sources; this does not introduce a cross-commit execution cache.

## Transfer and access

`docs-rtd-transfer.yml` runs trusted code from `master` after a successful source
workflow. It verifies that the commit is still the current `master`. It then
obtains temporary GitHub storage links
and publishes them in a GitHub check for that RTD project. It starts the RTD
build using the existing `SCPY_RTD_API_TOKEN` Actions secret and refreshes the
links every 20 seconds until the build finishes, for at most 25 minutes.

Automatic transfers are serialized per RTD project, source repository and
branch. A queued transfer checks the current master commit before starting RTD
and skips superseded commits.

RTD uses the public check and public GitHub metadata to verify the source run,
commit, artifact IDs and archive digests. The existing source manifests also
verify the package version and each restored file. RTD receives no GitHub token.
The transfer job never checks out or executes PR code and its RTD credential
remains on the trusted GitHub runner. PR jobs do not receive private Corn data;
they retain the existing public Corn download. Trusted master execution retains
the separate private Corn input. Only documentation outputs are transferred.

## Enable and verify

1. Leave the GitHub repository variable `RTD_RESULTS_PROJECT` unset to disable
   automatic transfer during initial testing. The nightly build still runs.
2. On the RTD test project `spectrochempy-artifacts-test`, add the **public**
   environment variable `SCPY_RTD_GITHUB_RESULTS=1` for `latest`. The variable
   contains no credential. Leave the legacy `SCPY_RTD_DOCS_ARTIFACTS` option disabled.
3. Dispatch **Documentation artifact prototype** on `master`. After it succeeds,
   dispatch **Publish prepared documentation on RTD** with its run ID and the
   test project. The transfer workflow must succeed, and RTD logs must show
   downloads of both artifacts and rendering from that same run, without
   notebook or gallery reexecution. Inspect figures, notebook downloads, gallery
   pages, API mini-galleries, navigation and NMR links. Measure RTD installation,
   download and rendering time separately from the GitHub execution time.
4. Set `RTD_RESULTS_PROJECT=spectrochempy-artifacts-test` to test the nightly
   transfer from master. The RTD webhook exits with code 183 when the prepared
   sources are unavailable. The transfer job triggers RTD when the nightly
   results are ready.
5. After the hosted `latest` tests succeed, set `SCPY_RTD_GITHUB_RESULTS=1`
   on the main RTD project and change `RTD_RESULTS_PROJECT` to `spectrochempy`.
   Verify the next scheduled or manually dispatched build. PR previews use
   RTD rendering without notebook or gallery execution.

Public Corn data are fetched once per execution job, with a 15-second network
timeout. A successful download must match the pinned size and SHA-256; the
verified local file and ZIP are then reused by all examples. A malformed or
changed download fails the job. A network failure marks Corn as unavailable:
only the four Corn gallery examples and notebook cells tagged `requires-corn`
are left unexecuted. Their source remains visible, with an explicit notice.
The artifact manifests and Actions summary list the omitted results.
Each affected gallery page displays a named **Corn unavailable** notice.
The HTML build checks that these notices are present before publication.

Trusted master builds still require their separately verified private Corn
fixture. They never silently fall back to incomplete scientific documentation.
No raw Corn input is included in public artifacts.

Release branches and older immutable checkouts keep their native RTD build.
The official repository prepares the full site nightly. The transfer requires
`RTD_RESULTS_PROJECT` and a successful run for the current master commit.
Manual producer dispatch remains available.
Manual transfer dispatch accepts only the official and test projects.
A transfer for a superseded commit is skipped. The transfer fails if RTD fails,
exceeds its budget or publishes a different commit.

## Roll back

Remove `RTD_RESULTS_PROJECT` from GitHub and `SCPY_RTD_GITHUB_RESULTS` from
RTD to disable artifact transfer. Current `latest` and PR previews then build
without execution. Release channels continue to build on RTD.
GitHub Pages workflows are independent of this arrangement.

## Direct HTML upload

The HTML publisher handles one successful producer run at a time per RTD
project. It checks the source commit against GitHub again just before
publication and uses the artifact digest from that run. It restores HTML into
a temporary directory and passes only that directory to the RTD upload client.
The publisher runs from the default branch and uses its own credentials.
PR build jobs have no RTD upload credential. Automatic publication still rejects
forks. The separate **Publish fork documentation preview** workflow is disabled
by default. It runs only when the repository variable `RTD_FORK_PREVIEW_ENABLED`
is set to the exact value `true`. Do not enable it until real tests establish
that RTD isolates preview domains and cookies from trusted documentation and
credentials. Once enabled, it can publish an explicitly selected successful
fork PR run to that PR's external version on
`spectrochempy-docs`. Only the GitHub accounts identified by IDs `2428474` and `10098314`
(currently `fernandezc` and `atravert`) may start or rerun it;
select `master` and provide the open PR number and producer run ID. The run
must match the current fork repository, branch and head SHA. A `docs-full`
label requires a successful job named as the full render. A fork can change
its producer workflow, forge that job or artifact, and supply arbitrary HTML.
The workflow name, job result and artifact digest identify the run and its bytes;
they do not prove the HTML was produced by an authentic or complete render.
The workflow rechecks the PR before upload.

Fork HTML is untrusted active web content. Verify that RTD isolates external
previews from trusted documentation and credentials before using this workflow;
the checks on source identity and archive paths do not establish web isolation.
The workflow checks the PR again after upload and fails if it can no longer
confirm the revision, but cannot retract the published preview. A PR can
change or close after that check too. Preview cleanup after closure has not
been demonstrated.

For manual qualification, select either `spectrochempy-artifacts-test` or
`spectrochempy-docs` and configure a GitHub environment with the same name.
Set its environment secret `SCPY_RTD_UPLOAD_TOKEN` to a token for that project. Dispatch **Upload HTML documentation to RTD** on
`master` with the ID of a successful documentation run. The default `smoke`
option uploads current master to `upload-smoke-<sha>`. Turn it off to test
the actual destination for a current source run. On the test and new projects, an
explicit `latest` is used if RTD has no native alias for `master`.
In the production project the publisher requires the existing mapping from
`latest` to `master` and sends the HTML for the tracked branch.

Direct release uploads to the legacy `spectrochempy` project are disabled.
Its releases and retention continue through the existing native RTD workflow.
That retention workflow cannot identify manually uploaded archives, so do not
upload numbered release archives to the legacy project while it manages them.
The two dedicated projects can receive direct release uploads.

For automatic publication, set the repository variable
`RTD_DIRECT_UPLOAD_PROJECT` to the chosen RTD project and set
`RTD_DIRECT_UPLOAD_CHANNELS` to a JSON list of the channels to enable.
For example, `["latest"]` starts with latest only. The other channel names
are `pr`, `prerelease`, and `stable` (which includes the numbered archive).
Configure a separate environment and secret for each project before enabling it.
Restrict each GitHub environment to the `master` branch in its deployment
branch rules so that pull request workflows cannot use its upload credential.
The project-scoped upload token for `spectrochempy-docs` only grants upload
permission. The publisher reads that public project's build and version status
without a token. It does not change version visibility with this token, so a
maintainer must check the visibility of release versions and hide a superseded
prerelease in the RTD dashboard until that operation is separately automated. Enable direct upload on the RTD project first.

- Same repository PRs publish their checked HTML to the RTD preview for
  the open PR at the current commit. Ordinary previews use the Sphinx build
  without notebook and gallery execution.
- On `master`, a push or nightly schedule produces a complete build.
  Successful current builds publish to latest. The prepared source workflow
  skips its automatic transfer once direct uploads own latest on that project.
- A published Core tag produces the complete build. The release workflow
  advances the protected documentation branches. The publisher checks the
  published tag and those branches before uploading a release candidate to
  `prerelease` or a final to its numbered archive and then `stable`.
  On the test project, it hides a superseded prerelease after the stable
  upload succeeds.
  Automatic pruning of uploaded releases is paused pending durable storage
  and a restoration policy.

To retry publication, rerun the upload job while its source artifact is
available and its destination still matches the source commit. A manual
dispatch on the test project can also replay eligible artifacts, including
a successful producer run dispatched for an existing published tag. To
return a channel to native builds, remove it from the JSON list and follow
RTD's procedure for removing its uploaded state and rebuilding the version.
Plan that step around the time required for the native build.
