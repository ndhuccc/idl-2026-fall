(async () => {
  const portableLink = document.querySelector('[data-jbd-player="portable"]');
  const setupLink = document.querySelector('[data-jbd-player="setup"]');
  if (!portableLink || !setupLink) return;

  const api = 'https://api.github.com/repos/ndhuccc/IDL115/releases';
  const releaseDownloads = 'https://github.com/ndhuccc/IDL115/releases/download';

  function playerVersion(release) {
    if (release?.draft !== false || release.prerelease !== false || typeof release.tag_name !== 'string') return null;
    return /^player-v((?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*))$/.exec(release.tag_name)?.[1] ?? null;
  }

  function playerDownloads(release, version) {
    if (!Array.isArray(release.assets)) return null;

    const directory = `${releaseDownloads}/${release.tag_name}`;
    const names = [`JianBauDau-Player-${version}.exe`, `JianBauDau-Player-Setup-${version}.exe`];
    const [portable, setup] = names.map(name => release.assets.find(asset =>
      asset?.name === name && asset.browser_download_url === `${directory}/${name}`
    )?.browser_download_url);

    return portable && setup ? { version, portable, setup } : null;
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);

  async function getReleaseData(url) {
    const response = await fetch(url, {
      credentials: 'omit',
      headers: { Accept: 'application/vnd.github+json' },
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(`GitHub Releases API: ${response.status}`);
    return response.json();
  }

  try {
    const latest = await getReleaseData(`${api}/latest`);
    if (typeof latest?.tag_name !== 'string') return;

    const version = playerVersion(latest);
    let downloads;
    if (version) {
      downloads = playerDownloads(latest, version);
    } else {
      // The repository also publishes products other than the Player.
      const recent = await getReleaseData(`${api}?per_page=50`);
      if (!Array.isArray(recent)) return;
      const candidates = recent.flatMap(release => {
        const version = playerVersion(release);
        const downloads = version && playerDownloads(release, version);
        return downloads ? [downloads] : [];
      });
      // A numeric comparison orders 1.10.0 after 1.9.0, regardless of release date.
      candidates.sort((a, b) => b.version.localeCompare(a.version, 'en', { numeric: true }));
      downloads = candidates[0];
    }

    if (!downloads) return;
    portableLink.href = downloads.portable;
    setupLink.href = downloads.setup;
    portableLink.textContent = `下載 Windows 免安裝版（${downloads.version}）`;
    setupLink.textContent = `下載 Windows 安裝版（${downloads.version}）`;
  } catch {
    // Both links already lead to the public releases page.
  } finally {
    clearTimeout(timeout);
  }
})();
