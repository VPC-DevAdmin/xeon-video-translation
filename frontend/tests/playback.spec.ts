import { test, expect } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const fixture = 'http://127.0.0.1:18088';
const media = path.join(os.tmpdir(), 'polyglot-playback-e2e');
const output = '/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/playback-ui-oct10';
// Real, synthetic HLS media exercises browser playback, never GPU output.
test.beforeAll(() => {
  fs.mkdirSync(media, {recursive:true}); fs.mkdirSync(output, {recursive:true});
  execFileSync('ffmpeg', ['-hide_banner','-loglevel','error','-y','-f','lavfi','-i','color=c=0x12334a:s=320x180:r=25','-f','lavfi','-i','sine=frequency=220:sample_rate=48000','-t','8','-c:v','libx264','-pix_fmt','yuv420p','-g','25','-c:a','aac',path.join(media,'final.mp4')]);
  execFileSync('ffmpeg', ['-hide_banner','-loglevel','error','-y','-i',path.join(media,'final.mp4'),'-c','copy','-hls_time','2','-hls_playlist_type','event','-hls_segment_filename',path.join(media,'stream-%03d.ts'),path.join(media,'stream.m3u8')]);
});
test.beforeEach(async ({page,request}) => {
  // Exercise hls.js explicitly, even when Chromium also offers native HLS.
  await page.addInitScript(() => {
    const original = HTMLMediaElement.prototype.canPlayType;
    HTMLMediaElement.prototype.canPlayType = function(type: string) { return type.includes('mpegurl') ? '' : original.call(this,type); };
  });
  await request.post(fixture+'/__reset');
  await request.post(fixture+'/__stream_begin');
  await page.goto('/');
  await page.getByLabel('Translation mode').selectOption('quality');
  await page.locator('input[type=file]').setInputFiles({name:'source.mp4',mimeType:'video/mp4',buffer:fs.readFileSync(path.join(media,'final.mp4'))});
  await page.getByRole('button',{name:'Translate',exact:true}).click();
  await expect(page.getByRole('region',{name:'Translated video'})).toBeVisible();
  await expect.poll(async()=>(await (await request.get(fixture+'/__requests')).json()).streamClients).toBeGreaterThan(0);
});
const segment = {ready_seconds:20,total_seconds:120,rate:0.3,can_play:true,index:0,kind:'speech'};

test('explicit playback, honest buffering and download only after final export', async ({page,request}) => {
  const panel=page.getByRole('region',{name:'Translated video'});
  await expect(panel.getByRole('button',{name:'Play now'})).toBeDisabled();
  await expect(panel.getByRole('button',{name:'Download video'})).toBeDisabled();
  await expect(panel.getByRole('progressbar',{name:'Current stage'})).not.toHaveAttribute('aria-valuenow');
  await request.post(fixture+'/__stream_update',{data:{event:'stage_started',data:{stage:'lipsync'},job:{current_stage:'lipsync',stages:[{name:'lipsync',status:'running',progress:null},{name:'mux',status:'pending'}]}}});
  await request.post(fixture+'/__stream_update',{data:{event:'stream_segment',data:segment}});
  await expect(panel.getByRole('button',{name:'Play now'})).toBeEnabled();
  await expect(panel.getByRole('progressbar',{name:'Video rendered'})).toHaveAttribute('aria-valuenow','17');
  await expect(panel.getByText('Preview ready. Playback may pause while more video renders.')).toBeVisible();
  const video=panel.getByLabel('Translated video preview');
  expect(await video.evaluate((v:HTMLVideoElement)=>v.paused)).toBe(true);
  await page.screenshot({path:path.join(output,'preview-ready.png'),fullPage:true,animations:'disabled'});
  await panel.getByRole('button',{name:'Play now'}).click();
  await expect(panel.getByRole('button',{name:'Playing',exact:true})).toBeVisible();
  await video.evaluate((v:HTMLVideoElement)=>v.pause());
  const before=await video.evaluate((v:HTMLVideoElement)=>({src:v.currentSrc,time:v.currentTime}));
  await request.post(fixture+'/__stream_update',{data:{event:'stream_end',job:{current_stage:'mux',stages:[{name:'mux',status:'running',progress:null}]}}});
  await expect(panel.getByText('Finishing export and quality checks…',{exact:true})).toBeVisible();
  await expect(panel.getByRole('button',{name:'Download video'})).toBeDisabled();
  await request.post(fixture+'/__stream_update',{data:{event:'job_completed',job:{status:'completed',stages:[{name:'mux',status:'done',output:{path:'final.mp4'}}]}}});
  await expect(panel.getByRole('link',{name:'Download video'})).toHaveAttribute('href',/\/artifacts\/final.mp4$/);
  const after=await video.evaluate((v:HTMLVideoElement)=>({src:v.currentSrc,time:v.currentTime}));
  expect(after).toEqual(before); // Completion preserves the stream and playhead.
  await expect(panel.getByRole('status').first()).toHaveText('Ready to download');
  await expect(panel.getByRole('progressbar',{name:'Video rendered'})).toHaveAttribute('aria-valuenow','100');
  await page.screenshot({path:path.join(output,'final-ready.png'),fullPage:true,animations:'disabled'});
});

test('browser play rejection does not falsely show playing',async({page,request})=>{
  await request.post(fixture+'/__stream_update',{data:{event:'stream_segment',data:segment}});
  await expect(page.getByRole('button',{name:'Play now'})).toBeEnabled();
  await page.getByLabel('Translated video preview').evaluate((v:HTMLVideoElement)=>{v.play=()=>Promise.reject(new Error('blocked'));});
  await page.getByRole('button',{name:'Play now'}).click();
  await expect(page.getByRole('region',{name:'Translated video'}).getByRole('alert')).toHaveText('Playback could not start. Press Play now to try again.');
  await expect(page.getByRole('button',{name:'Play now'})).toBeEnabled();
  await expect(page.getByRole('button',{name:'Playing',exact:true})).toHaveCount(0);
});

test('completion without a final artifact keeps downloads locked',async({page,request})=>{
  await request.post(fixture+'/__stream_update',{data:{event:'job_completed',job:{status:'completed',stages:[{name:'mux',status:'done',output:{}}]}}});
  await expect(page.getByText('Final video unavailable',{exact:true})).toBeVisible();
  await expect(page.getByRole('button',{name:'Download video'})).toBeDisabled();
  await expect(page.getByRole('link',{name:'Download video'})).toHaveCount(0);
});

test('mobile progress and action layout fits the viewport',async({page,request})=>{
  await page.setViewportSize({width:390,height:844});
  await request.post(fixture+'/__stream_update',{data:{event:'stage_started',data:{stage:'lipsync'},job:{current_stage:'lipsync',stages:[{name:'lipsync',status:'running',progress:null},{name:'mux',status:'pending'}]}}});
  await request.post(fixture+'/__stream_update',{data:{event:'stream_segment',data:{...segment,ready_seconds:110,rate:1}}});
  await expect(page.getByRole('button',{name:'Play now'})).toBeEnabled();
  await expect(page.getByText('Preview ready. Enough video is buffered at the current render rate.')).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  await page.screenshot({path:path.join(output,'preview-mobile.png'),fullPage:true,animations:'disabled'});
});

test('a missed completion event recovers through polling and loads the final file',async({page,request})=>{
  await request.post(fixture+'/__stream_update',{data:{job:{status:'completed',stages:[{name:'mux',status:'done',output:{path:'final.mp4'}}]}}});
  const panel=page.getByRole('region',{name:'Translated video'});
  await expect(panel.getByRole('link',{name:'Download video'})).toBeVisible({timeout:9000});
  await expect(panel.getByRole('button',{name:'Play now'})).toBeEnabled();
  expect(await panel.getByLabel('Translated video preview').evaluate((v:HTMLVideoElement)=>v.paused)).toBe(true);
});

test('unsupported early playback falls back to the completed MP4',async({page,request})=>{
  await page.evaluate(()=>{for(const key of ['MediaSource','ManagedMediaSource','WebKitMediaSource'])Object.defineProperty(window,key,{value:undefined,configurable:true});});
  await request.post(fixture+'/__stream_update',{data:{event:'stream_segment',data:segment}});
  const panel=page.getByRole('region',{name:'Translated video'});
  await expect(panel.getByRole('alert')).toContainText('Early playback is unavailable');
  await expect(panel.getByRole('button',{name:'Play now'})).toBeDisabled();
  await request.post(fixture+'/__stream_update',{data:{event:'job_completed',job:{status:'completed',stages:[{name:'mux',status:'done',output:{path:'final.mp4'}}]}}});
  await expect(panel.getByRole('button',{name:'Play now'})).toBeEnabled();
  await expect(panel.getByLabel('Translated video preview')).toHaveAttribute('src',/\/final.mp4$/);
});

test('a new translation clears the old preview and download readiness',async({page,request})=>{
  await request.post(fixture+'/__stream_update',{data:{event:'stream_segment',data:segment}});
  const panel=page.getByRole('region',{name:'Translated video'});
  await expect(panel.getByRole('button',{name:'Play now'})).toBeEnabled();
  await request.post(fixture+'/__stream_update',{data:{event:'job_completed',job:{status:'completed',stages:[{name:'mux',status:'done',output:{path:'final.mp4'}}]}}});
  await expect(panel.getByRole('link',{name:'Download video'})).toBeVisible();
  await request.post(fixture+'/__stream_begin');
  await page.getByRole('button',{name:'Translate',exact:true}).click();
  await expect(panel.getByRole('progressbar',{name:'Video rendered'})).toHaveAttribute('aria-valuenow','0');
  await expect(panel.getByRole('button',{name:'Play now'})).toBeDisabled();
  await expect(panel.getByRole('button',{name:'Download video'})).toBeDisabled();
  await expect(panel.getByLabel('Translated video preview')).toBeHidden();
});
