# Prepare notebooks and galleries on GitHub, publish on Read the Docs

The documentation can keep Read the Docs hosting, versions, search, subprojects
and pull request previews while executing its notebooks and galleries on GitHub.
RTD installs the documentation dependencies, retrieves the prepared sources for
its exact commit, verifies them and renders the integrated Sphinx site.

The two execution jobs run in parallel in `docs-artifact-prototype.yml`. Its
render job checks that their results build together, including the released NMR
plugin. Failed execution or strict rendering prevents publication. Every build
executes fresh sources; this does not introduce a cross-commit execution cache.

## Transfer and access

`docs-rtd-transfer.yml` runs trusted code from `master` after a successful source
workflow. It verifies that the commit is still the current `master` or the head
of an open PR targeting `master`. It then obtains temporary GitHub storage links
and publishes them in a GitHub check for that RTD project. It starts the RTD
build using the existing `SCPY_RTD_API_TOKEN` Actions secret and refreshes the
links every 20 seconds until the build finishes, for at most 25 minutes.

Automatic transfers are serialized per RTD project, source repository and
branch. Two forks with the same branch name have independent queues. A queued
transfer checks the current PR head before starting RTD and skips superseded
commits.

RTD uses the public check and public GitHub metadata to verify the source run,
commit, artifact IDs and archive digests. The existing source manifests also
verify the package version and each restored file. RTD receives no GitHub token.
The transfer job never checks out or executes PR code and its RTD credential
remains on the trusted GitHub runner. PR jobs do not receive private Corn data;
they retain the existing public Corn download. Trusted master execution retains
the separate private Corn input. Only documentation outputs are transferred.

## Enable and verify

1. Merge the workflows with automatic operation disabled: leave the GitHub
   repository variable `RTD_RESULTS_PROJECT` unset.
2. On the RTD test project `spectrochempy-artifacts-test`, add the **public**
   environment variable `SCPY_RTD_GITHUB_RESULTS=1`. Public is necessary for
   external PR previews; the variable contains no credential. Leave the legacy
   `SCPY_RTD_DOCS_ARTIFACTS` option disabled.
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
