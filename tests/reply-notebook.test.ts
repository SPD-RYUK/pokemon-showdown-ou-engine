import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';

it('packages only numerical training inputs for GPU fitting and refuses ragged features', () => {
  const dir = mkdtempSync(join(tmpdir(), 'reply-'));
  try {
    const build = () => execFileSync('python3', ['scripts/reply-notebook.py', dir], {stdio:'pipe'});
    const train = join(dir, 'train.jsonl');
    const row = JSON.stringify({battleHash:'private',x:[1,2],y:0}) + '\n';
    writeFileSync(train, row + '{"x":[3,4],"y":1}\n');
    build();
    const notebook = readFileSync(join(dir,'reply.ipynb'),'utf8');
    expect(notebook).toContain('trainSha256');
    expect(notebook).toContain('cuda');
    expect(notebook).not.toContain('private');
    writeFileSync(train, row + '{"x":[1],"y":1}\n');
    expect(build).toThrow(/feature/);
  } finally {
    rmSync(dir,{recursive:true,force:true});
  }
});

it('packages value targets including draws in a separately versioned notebook', () => {
  const dir = mkdtempSync(join(tmpdir(), 'value-'));
  try {
    writeFileSync(join(dir,'train.jsonl'), [0,0.5,1].map(y => JSON.stringify({x:[y],y})).join('\n'));
    execFileSync('python3', ['scripts/reply-notebook.py', dir, '--value'], {stdio:'pipe'});
    const notebook = readFileSync(join(dir,'value.ipynb'),'utf8');
    expect(notebook).toContain('value-v1');
    expect(notebook).toContain('/kaggle/working/value.json');
  } finally { rmSync(dir,{recursive:true,force:true}); }
});
