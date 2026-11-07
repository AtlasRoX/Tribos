## Unreleased

### Features

- **physis**: The molecular point group of a structure, from its relaxed 3D geometry and its most symmetric
  low-energy conformer

- **physis**: Bridged and spiro ring names (bicyclo[a.b.c], spiro[a.b]) and skeletal replacement (oxa, aza, thia) are
  built from their names

- **physis**: Answer options given as SMILES are numbered alike, so their geometries can be compared atom by atom

- **agents**: Opt-in majority voting over several drafts for multiple-choice questions

### Bug Fixes

- **agents**: "The difference between" two quantities is reported as a positive amount, with which one is larger

- **website**: The benchmark table shows one complete run of the current version

- **writer**: A named system such as the Lorenz equations is integrated in seconds, within its time limit

- **verify**: Values stated at two named points ("at r = 0 ... at r = 1 ...") are no longer read as a contradiction

- **deps**: Language-model client libraries and file locking moved to releases without known advisories
