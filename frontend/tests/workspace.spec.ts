import {test,expect} from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
const output='/Users/chrisbranch/Documents/Codex/2026-10-03/re/outputs/aurora-project-ui';
test.beforeEach(async({request})=>{await request.post('http://127.0.0.1:18088/__reset');});
for (const viewport of [{name:'desktop',width:1440,height:1000},{name:'mobile',width:390,height:844}]) {
  test(`Aurora navigation and layouts at ${viewport.name}`, async({page})=>{
    await page.setViewportSize(viewport);
    fs.mkdirSync(output,{recursive:true});
    for (const [url,label] of [['/','Translate'],['/studio','Library & editor'],['/live','Webcam'],['/avatar','Portrait avatar']]) {
      await page.goto(url);
      await expect(page.getByRole('navigation',{name:'Workspace navigation'}).getByRole('link',{name:label,exact:true})).toHaveAttribute('aria-current','page');
      await expect(page.getByRole('heading',{level:1})).toBeVisible();
      if(url==='/avatar'&&viewport.name==='desktop')await expect(page.getByRole('button',{name:'Start conversation'})).toBeInViewport();
      expect(await page.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
      await page.screenshot({path:path.join(output,`${url.slice(1)||'translate'}-${viewport.name}.png`),fullPage:true});
    }
  });
}
test('source preview and advanced options leave the main workflow clear',async({page})=>{
  await page.goto('/');
  await expect(page.getByText('Pipeline',{exact:true})).toHaveCount(0);
  await expect(page.getByText('Voice options',{exact:true}).locator('..')).not.toHaveAttribute('open','');
  await page.locator('input[type=file]').setInputFiles({name:'source.mp4',mimeType:'video/mp4',buffer:Buffer.from('fixture')});
  await expect(page.getByLabel('Source video preview')).toHaveAttribute('src',/^blob:/);
  await expect(page.getByRole('button',{name:'Translate',exact:true})).toBeEnabled();
  await page.getByRole('button',{name:'Choose a different file'}).click();
  await expect(page.getByLabel('Source video preview')).toHaveCount(0);
});
test('library filtering, job deep links and collapsed options',async({page})=>{
  await page.goto('/studio?job='+ 'a'.repeat(32));
  await expect(page.getByLabel('Translation segment 1')).toHaveValue('Hola');
  await expect(page.getByLabel('Glossary')).toBeHidden();
  await page.getByRole('searchbox',{name:'Search videos'}).fill('missing');
  await expect(page.getByText('No videos match your search.')).toBeVisible();
  await page.getByRole('searchbox',{name:'Search videos'}).fill('sample');
  await expect(page.getByRole('button',{name:'sample.mp4',exact:true})).toBeVisible();
  await page.getByLabel('Filter videos').selectOption('completed');
  await expect(page.getByText('No videos match your search.')).toBeVisible();
  await page.getByLabel('Filter videos').selectOption('failed');
  await expect(page.getByRole('button',{name:'sample.mp4',exact:true})).toBeVisible();
});
test('deleting a job requires confirmation and cancellation preserves it',async({page,request})=>{
  await page.goto('/studio?job='+ 'a'.repeat(32));
  await expect(page.getByLabel('Translation segment 1')).toBeVisible();
  await page.getByText('Job actions & downloads',{exact:true}).click();
  let deletionRequested=false;
  page.on('request',r=>{if(r.method()==='DELETE'&&r.url().includes('/jobs/'))deletionRequested=true;});
  page.once('dialog',dialog=>dialog.dismiss());
  await page.getByRole('button',{name:'Delete job and files'}).click();
  expect(deletionRequested).toBe(false);
  await expect(page.getByLabel('Translation segment 1')).toBeVisible();
});
test('studio editor remains within a narrow viewport',async({page})=>{
  await page.setViewportSize({width:390,height:844});
  await page.goto('/studio?job='+ 'a'.repeat(32));
  await expect(page.getByLabel('Translation segment 1')).toBeVisible();
  await page.getByText('Voice and quality options',{exact:true}).click();
  await page.getByText('Pronunciation profile',{exact:true}).click();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({path:path.join(output,'editor-mobile.png'),fullPage:true});
});

test('unavailable services give a clear recovery message',async({page})=>{
  await page.route('**/api/jobs?limit=100',route=>route.fulfill({status:502,body:'Upstream unavailable'}));
  await page.goto('/studio');
  await expect(page.getByRole('main').getByRole('alert')).toHaveText('Video services are temporarily unavailable. Try again shortly.');
});
