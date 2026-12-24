import { expect, it, vi } from 'vitest';
import { ShowdownClient, type TransportHandlers } from '../src/live/client.js';

it('announces a disconnect immediately and rejoins once after identification on the new socket', async () => {
  const sockets: TransportHandlers[] = [];
  const sent: string[] = [];
  const onLogin = vi.fn();
  const onDisconnect = vi.fn();
  const client = new ShowdownClient({
    url: 'ws://test', name: 'BotA', onLogin, onDisconnect, sleep: async () => {},
    transportFactory: (_, handlers) => {
      sockets.push(handlers);
      return { send: command => sent.push(command), close: () => handlers.close?.() };
    },
  });
  const login = '|updateuser| BotA|1|0|{}';
  const connected = client.connect();
  sockets[0]!.message!(login);
  await connected;
  sockets[0]!.message!('>battle-test\n|turn|2');
  client.dropConnection();
  expect(onDisconnect).toHaveBeenCalledTimes(1);
  await Promise.resolve();
  sockets[1]!.message!(login);
  sockets[1]!.message!(login);
  expect(sent).toEqual(['|/join battle-test']);
  expect(onLogin).toHaveBeenCalledTimes(2);
  client.close();
});
