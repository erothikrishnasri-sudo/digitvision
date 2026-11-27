declare module 'mnist' {
  export interface MnistSample {
    input: number[];
    output: number[];
  }
  export function set(
    trainingCount: number,
    testCount?: number
  ): {
    training: MnistSample[];
    test: MnistSample[];
  };
  const mnistDefault: {
    set: typeof set;
  };
  export default mnistDefault;
}
