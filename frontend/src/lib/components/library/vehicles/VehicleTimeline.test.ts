/** The timeline of a plate: photos and videos in one list, a video opens at its second, the order and the days re-read it, and a refusal is shown in the server's sentence. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { VehicleSighting, VehicleSightings } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import VehicleTimeline from './VehicleTimeline.svelte';

const api = vi.hoisted(() => ({ getVehicleSightings: vi.fn() }));
vi.mock('$lib/api_libraryVehicles', () => api);

laidOut();

const reading = {
  vehicle_item: 'c1',
  box_id: 'b1',
  bbox_norm: [0.4, 0.5, 0.6, 0.6],
  text: 'AB-123-CD',
  tier: 'confident',
  agreement: 'agree',
  texts: null,
  reader: null,
  source: 'reader',
};
const sighting = (over: Partial<VehicleSighting> = {}): VehicleSighting => ({
  sighting_id: 'p.c1.b1',
  kind: 'photo',
  image_id: 'img1',
  thumbnail_url: '/curation/projects/holiday/images/img1/thumbnail',
  box: [0.4, 0.5, 0.6, 0.6],
  seen_at: '2024-03-02T09:10:00',
  seen_utc: '2024-03-02T08:10:00',
  video_t_s: null,
  video_end_s: null,
  place: null,
  reading,
  open: { image_id: 'img1', t: null },
  redact: [],
  redact_pending: false,
  ...over,
});
const video = sighting({
  sighting_id: 'v.vid1.3',
  kind: 'video',
  image_id: 'vid1',
  video_t_s: 42,
  video_end_s: 50,
  open: { image_id: 'vid1', t: 42 },
  place: { lat: 38.7, lon: -9.2 },
});
const page = (...sightings: VehicleSighting[]): VehicleSightings => ({
  vehicle_id: 'AB123CD',
  sightings,
  next_cursor: null,
});
const rows = (el: HTMLElement) => [
  ...el.querySelectorAll<HTMLAnchorElement>('[data-testid="vehicle-sighting"]'),
];

beforeEach(() => api.getVehicleSightings.mockReset());

describe('VehicleTimeline', () => {
  it('lists photos and videos, and a video opens at the second the vehicle came into view', async () => {
    api.getVehicleSightings.mockResolvedValue(page(sighting(), video));
    const el = mountUi(VehicleTimeline, {
      vehicleId: 'AB123CD',
      plate: 'AB-123-CD',
      count: 2,
    });
    await vi.waitFor(() => expect(api.getVehicleSightings).toHaveBeenCalled());
    await settle();
    const [photo, clip] = rows(el);
    expect(photo!.getAttribute('href')).toContain('/library/photo/img1');
    const query = (a: HTMLAnchorElement) => new URL(a.href).searchParams;
    expect(query(photo!).has('t')).toBe(false);
    expect(clip!.getAttribute('href')).toContain('/library/photo/vid1');
    expect(query(clip!).get('t')).toBe('42');
    expect(query(clip!).get('plate_text')).toBe('AB-123-CD');
    expect(clip!.textContent).toContain('Video');
    expect(clip!.querySelector('[data-testid="sighting-place"]')).not.toBeNull();
    expect(photo!.querySelector('[data-testid="sighting-place"]')).toBeNull();
    const box = photo!.querySelector<HTMLElement>('[data-testid="sighting-plate-box"]')!;
    expect([box.style.left, box.style.top]).toEqual(['40%', '50%']);
  });

  it('draws the served cover over the thumbnail of a photo and of a video, and covers a picture whose boxes are not all there', async () => {
    api.getVehicleSightings.mockResolvedValue(
      page(
        sighting({
          redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.3] }],
        }),
        video,
        sighting({ sighting_id: 'p.c2.b1', redact_pending: true }),
      ),
    );
    const el = mountUi(VehicleTimeline, {
      vehicleId: 'AB123CD',
      plate: 'AB-123-CD',
      count: 3,
    });
    await vi.waitFor(() => expect(api.getVehicleSightings).toHaveBeenCalled());
    await settle();
    const [covered, plain, pending] = rows(el);
    const box = covered!.querySelector<HTMLElement>('[data-testid="redact-box"]')!;
    expect([box.dataset.kind, box.dataset.style]).toEqual(['face', 'blur']);
    expect(plain!.querySelector('[data-testid="redact-box"]')).toBeNull();
    expect(pending!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
  });

  it('reads the list again in the other order', async () => {
    api.getVehicleSightings.mockResolvedValue(page(sighting()));
    const el = mountUi(VehicleTimeline, {
      vehicleId: 'AB123CD',
      plate: 'AB-123-CD',
      count: 1,
    });
    await vi.waitFor(() => expect(api.getVehicleSightings).toHaveBeenCalledTimes(1));
    expect(api.getVehicleSightings.mock.calls[0]![1]).toMatchObject({ order: 'newest' });
    const oldest = [...el.querySelectorAll<HTMLElement>('[role="radio"]')].find((r) =>
      /oldest/i.test(r.textContent ?? ''),
    )!;
    oldest.click();
    await vi.waitFor(() => expect(api.getVehicleSightings).toHaveBeenCalledTimes(2));
    expect(api.getVehicleSightings.mock.calls[1]![1]).toMatchObject({ order: 'oldest' });
  });

  it('shows the served refusal and reads again once the days are narrowed', async () => {
    const sentence = 'This plate was read more than 20,000 times: choose fewer days.';
    api.getVehicleSightings.mockRejectedValueOnce(
      new ApiError(400, '/x', {
        detail: { error: 'vehicle_too_many_sightings', message: sentence },
      }),
    );
    const el = mountUi(VehicleTimeline, {
      vehicleId: 'AB123CD',
      plate: 'AB-123-CD',
      count: 30000,
    });
    await vi.waitFor(() =>
      expect(
        el.querySelector('[data-testid="vehicle-timeline-refused"]')!.textContent,
      ).toContain(sentence),
    );
    api.getVehicleSightings.mockResolvedValue(page(sighting()));
    const from = el.querySelector<HTMLInputElement>('[data-testid="vehicle-from"]')!;
    from.value = '2024-03-01';
    from.dispatchEvent(new Event('input', { bubbles: true }));
    await vi.waitFor(() => expect(api.getVehicleSightings).toHaveBeenCalledTimes(2));
    expect(api.getVehicleSightings.mock.calls[1]![1].from).toBe('2024-03-01T00:00:00Z');
    await settle();
    expect(el.querySelector('[data-testid="vehicle-timeline-refused"]')).toBeNull();
    expect(rows(el).length).toBe(1);
  });
});
