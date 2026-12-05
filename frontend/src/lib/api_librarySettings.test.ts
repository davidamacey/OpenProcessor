import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { getHolidayCountries, getHolidayRegions } from '$lib/api_librarySettings';

const fetchMock = vi.fn();
const L = '/curation/projects/holiday/library';

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() =>
    Promise.resolve(
      new Response('{}', {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    ),
  );
  vi.stubGlobal('fetch', fetchMock);
  setScopedPrefix('/curation/projects/holiday');
});

describe('holiday place routes', () => {
  it('reads the countries and the regions of one country', async () => {
    await getHolidayCountries();
    await getHolidayRegions('US');
    const path = (n: number) =>
      new URL((fetchMock.mock.calls[n] as [string])[0], 'http://x').pathname;
    expect(path(0)).toBe(`${L}/holiday-countries`);
    expect(path(1)).toBe(`${L}/holiday-countries/US/regions`);
  });
});
